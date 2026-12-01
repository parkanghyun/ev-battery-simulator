"""Empirical-pattern synthetic routes with audited, independently requested hard events."""
import json
import random
from .config import ConfigError,ROOT,numeric
from .route import RouteProfile,driving_dynamics
from .vehicle import drive_demand

ACCEL_THRESHOLD=1.5
BRAKE_THRESHOLD=1.3


class HardEventCounter:
    """One continuous threshold-exceeding interval is one episode."""
    def __init__(self):
        self.counts={"hard_acceleration":0,"hard_braking":0}
        self.previous="none"

    def observe(self,acceleration):
        kind=("hard_acceleration" if acceleration>=ACCEL_THRESHOLD-1e-8 else
              "hard_braking" if acceleration<=-BRAKE_THRESHOLD+1e-8 else "none")
        if kind!="none" and kind!=self.previous:
            self.counts[kind]+=1
        self.previous=kind
        return kind,0 if kind=="none" else self.counts[kind]


def catalog():
    return json.loads((ROOT/"calibration/drive_catalog.json").read_text(encoding="utf-8"))


class DataDriveProfile(RouteProfile):
    def __init__(self,spec,vehicle,seed=42):
        expected={"mode","distance_km","max_speed_kph","hard_acceleration_count","hard_braking_count"}
        if not isinstance(spec,dict) or set(spec)!=expected:
            raise ConfigError("주행 모드·거리·속도·급가감속 횟수를 확인하세요.")
        if spec["mode"] not in ("urban","highway","general"):
            raise ConfigError("도심·고속도로·일반 임의 주행 중 선택하세요.")
        numeric(spec["distance_km"],"주행 거리 km",.05,1000)
        numeric(spec["max_speed_kph"],"최고 속도 km/h",5,160)
        for key in ("hard_acceleration_count","hard_braking_count"):
            if type(spec[key]) is not int or not 0<=spec[key]<=100:
                raise ConfigError("급가속·급제동 횟수는 0~100 사이 정수로 입력하세요.")
        if max(spec["hard_acceleration_count"],spec["hard_braking_count"]) and spec["max_speed_kph"]<20:
            raise ConfigError("급가감속 횟수를 넣으려면 최고 속도를 20km/h 이상으로 설정하세요.")
        self.path=None
        self.preserve_time=True
        self.legs=[]
        self.distance_km=spec["distance_km"]
        mode=spec["mode"]
        speed=spec["max_speed_kph"]
        rng=random.Random(seed)
        data=catalog()
        pool=data["profiles"][mode]
        if mode=="urban":
            pool=[t for t in pool if any(a["speed_fraction"]==0 for a in t["anchors"])]
        elif mode=="highway":
            pool=[t for t in pool if not any(a["speed_fraction"]==0 for a in t["anchors"])]
        if not pool:
            raise ConfigError("해당 모드의 주행 패턴이 없습니다.")
        chosen=[];nodes=[];original_distance=0.
        # Compose recorded blocks; timing/ramps are subsequently refitted to distance.
        while original_distance<self.distance_km and len(chosen)<128:
            template=rng.choice(pool)
            chosen.append(template)
            for anchor in template["anchors"]:
                v=speed*anchor["speed_fraction"]
                hold=anchor["hold_s"]
                nodes.append(dict(v=v,hold=hold,style="normal",source_id=template["id"]))
                original_distance+=v*hold/3600
        if not nodes or original_distance<=0:
            raise ConfigError("사용 가능한 주행 패턴이 없습니다.")
        hard_a=spec["hard_acceleration_count"]
        hard_b=spec["hard_braking_count"]
        styles=driving_dynamics()
        power_cap=styles["planning_battery_power_limit_kw"]*1000
        normal_a=min(styles["styles"]["normal"]["acceleration_mps2"],ACCEL_THRESHOLD*.8)
        normal_b=min(styles["styles"]["normal"]["braking_mps2"],BRAKE_THRESHOLD*.8)
        high_a=styles["styles"]["hard"]["acceleration_mps2"]
        high_b=styles["styles"]["hard"]["braking_mps2"]

        def inject(base):
            positions={}
            for i in range(max(hard_a,hard_b)):
                position=min(len(base)-1,int((i+1)*len(base)/(max(hard_a,hard_b)+1)))
                positions.setdefault(position,[]).append(i)
            expanded=[]
            for j,node in enumerate(base):
                expanded.append(node)
                for i in positions.get(j,[]):
                    # Controlled maneuvers are explicit additions, not claimed raw observations.
                    low=0. if mode=="urban" else min(speed*.4,40.)
                    expanded.extend([
                        dict(v=speed,hold=0.,style="normal"),
                        dict(v=low,hold=0.,style="hard" if i<hard_b else "normal"),
                        dict(v=speed,hold=0.,style="hard" if i<hard_a else "normal")])
            expanded.append(dict(v=0.,hold=0.,style="normal"))
            return expanded

        def motion(base):
            stages=[];v=0.;minimum=0.;holding_distance=0.
            for node in inject(base):
                target=node["v"]
                points=[(0.,v)]
                while abs(target-v)>1e-8:
                    increasing=target>v
                    limit=(high_a if node["style"]=="hard" else normal_a) if increasing else (
                        high_b if node["style"]=="hard" else normal_b)
                    next_v=min(target,v+limit*3.6) if increasing else max(target,v-limit*3.6)
                    if increasing and drive_demand(vehicle,v,next_v,0,1)["requested_battery_power_w"]>power_cap:
                        lo,hi=v,next_v
                        for _ in range(35):
                            mid=(lo+hi)/2
                            if drive_demand(vehicle,v,mid,0,1)["requested_battery_power_w"]>power_cap:
                                hi=mid
                            else:
                                lo=mid
                        next_v=lo
                    if abs(next_v-v)<1e-6 or len(points)>1800:
                        raise ConfigError("현재 속도·차량 부하로 계획 전력 범위를 넘습니다.")
                    minimum+=(v+next_v)/2/3600
                    points.append((points[-1][0]+1,next_v))
                    v=next_v
                holding_distance+=target*node["hold"]/3600
                stages.append((node,points))
            return stages,minimum,holding_distance

        # Short trips use a thinner subset of the same observed anchors.
        attempts=[]
        peak_index=max(range(len(nodes)),key=lambda i:nodes[i]["v"])
        for stride in (1,2,4,8,16,32,64,128,256):
            indices=sorted(set(range(0,len(nodes),stride))|{len(nodes)-1,peak_index})
            attempts.append([nodes[i] for i in indices])
        attempts.append([nodes[peak_index]])
        selected=None
        for base in attempts:
            stages,minimum,hold_distance=motion(base)
            if minimum<=self.distance_km+1e-10 and hold_distance>0:
                selected=(base,stages,minimum,hold_distance)
                break
        if selected is None:
            raise ConfigError(f"급가속 {hard_a}회·급제동 {hard_b}회와 현재 속도를 넣으려면 최소 {minimum:.3f}km가 필요합니다. 거리를 늘리거나 횟수·속도를 줄이세요.")
        base,stages,minimum,hold_distance=selected
        factor=max(0.,(self.distance_km-minimum)/hold_distance)
        self.rows=[(0.,0.,0.)]
        for node,points in stages:
            start=self.rows[-1][0]
            self.rows.extend((start+t,v,0.) for t,v in points[1:])
            hold=node["hold"]*(factor if node["v"]>0 else 1)
            if hold>1e-8:
                self.rows.append((self.rows[-1][0]+hold,node["v"],0.))
        self.times=[r[0] for r in self.rows]
        self.duration_s=self.times[-1]
        if self.duration_s>86400:
            raise ConfigError("전체 주행 계획은 24시간 이내로 설정하세요.")
        counter=HardEventCounter()
        schedule=[]
        last_id=None
        for a,b in zip(self.rows,self.rows[1:]):
            kind,event_id=counter.observe((b[1]-a[1])/3.6/(b[0]-a[0]))
            key=(kind,event_id)
            if kind!="none":
                if key!=last_id:
                    schedule.append(dict(event_type=kind,event_id=event_id,start_s=a[0],end_s=b[0]))
                else:
                    schedule[-1]["end_s"]=b[0]
            last_id=key
        requested=dict(hard_acceleration=hard_a,hard_braking=hard_b)
        if counter.counts!=requested:
            raise ConfigError("현재 조건에서 요청한 급가감속 횟수를 구현할 수 없습니다. 거리·속도를 조절하세요.")
        self.event_summary=dict(requested=requested,planned=dict(counter.counts),
            thresholds_mps2=dict(hard_acceleration=ACCEL_THRESHOLD,hard_braking=-BRAKE_THRESHOLD),
            definition="One continuous threshold-exceeding interval counts as one event.")
        self.schedule=schedule
        used_sources={node["source_id"] for node in base}
        sources={t["id"]:{k:t[k] for k in ("id","source_file","source_start_s","source_end_s","source_split")} for t in chosen if t["id"] in used_sources}
        self.metadata=dict(mode=mode,seed=seed,maximum_speed_kph=speed,
            requested_distance_km=self.distance_km,source_templates=list(sources.values()),
            input_anchor_count=len(nodes),retained_anchor_count=len(base),moving_hold_scale=factor,
            event_summary=self.event_summary,
            description="Synthetic recombination of TRAIN10s median speed anchors, ordinary ramps, and added controlled hard maneuvers.",
            limitations=data["limitations"])
