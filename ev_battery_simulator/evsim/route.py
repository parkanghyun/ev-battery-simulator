"""Distance-exact stop-to-stop routes, with empirical acceleration and power bounds."""
import bisect
import json
from .config import ConfigError,ROOT,numeric
from .vehicle import drive_demand


def driving_dynamics():
    return json.loads((ROOT/"calibration/driving_dynamics.json").read_text(encoding="utf-8"))


class RouteProfile:
    def __init__(self,segments,vehicle):
        if not isinstance(segments,list) or not 1<=len(segments)<=12:
            raise ConfigError("주행 구간은 1~12개로 입력하세요.")
        self.path=None
        self.preserve_time=True
        self.rows=[(0.,0.,0.)]
        self.legs=[]
        styles=driving_dynamics()
        cap=styles["planning_battery_power_limit_kw"]*1000
        for index,s in enumerate(segments):
            fields={"target_speed_kph","distance_km","acceleration_style","braking_style",
                    "stop_duration_s","grade_pct"}
            if not isinstance(s,dict) or set(s)!=fields:
                raise ConfigError("주행 구간 항목을 확인하세요.")
            numeric(s["target_speed_kph"],"목표 속도 km/h",5,160)
            numeric(s["distance_km"],"주행 거리 km",.05,1000)
            numeric(s["stop_duration_s"],"구간 뒤 정차 시간",0,14400)
            numeric(s["grade_pct"],"도로 경사 %",-10,10)
            if s["acceleration_style"] not in styles["styles"] or s["braking_style"] not in styles["styles"]:
                raise ConfigError("가속·제동 강도를 선택하세요.")
            accel=styles["styles"][s["acceleration_style"]]["acceleration_mps2"]
            brake=styles["styles"][s["braking_style"]]["braking_mps2"]
            top=s["target_speed_kph"]
            grade=s["grade_pct"]
            ramp=[(0.,0.)]
            # One-second linear speed pieces; reduce acceleration at high power.
            while ramp[-1][1] < top-1e-9:
                t,v=ramp[-1]
                chosen=min(top,v+accel*3.6)
                if drive_demand(vehicle,v,chosen,grade,1)["requested_battery_power_w"]>cap:
                    lo,hi=v,chosen
                    for _ in range(40):
                        mid=(lo+hi)/2
                        if drive_demand(vehicle,v,mid,grade,1)["requested_battery_power_w"]>cap:
                            hi=mid
                        else:
                            lo=mid
                    chosen=lo
                if chosen-v<1e-5 or len(ramp)>1800:
                    raise ConfigError(f"{index+1}구간: 경사·속도 조건이 실차 기록 기반 계획 전력 범위를 넘습니다.")
                ramp.append((t+1,chosen))
            decel=[(0.,top)]
            while decel[-1][1]>1e-9:
                t,v=decel[-1]
                decel.append((t+1,max(0,v-brake*3.6)))
            def distance(points):
                return sum((a[1]+b[1])/2*(b[0]-a[0])/3600 for a,b in zip(points,points[1:]))
            minimum=distance(ramp)+distance(decel)
            if s["distance_km"]<minimum-1e-10:
                raise ConfigError(f"{index+1}구간: {top:g}km/h까지 가속·정지하려면 최소 {minimum:.3f}km가 필요합니다. 거리나 강도를 조절하세요.")
            cruise=(s["distance_km"]-minimum)/top*3600
            start=self.rows[-1][0]
            # Grade changes at a stationary boundary; its one-point interpolation is immaterial.
            self.rows[-1]=(start,0.,grade)
            self.rows.extend((start+t,v,grade) for t,v in ramp[1:])
            cruise_end=self.rows[-1][0]+cruise
            if cruise>1e-10:
                self.rows.append((cruise_end,top,grade))
            self.rows.extend((cruise_end+t,v,grade) for t,v in decel[1:])
            driving_end=self.rows[-1][0]
            if s["stop_duration_s"]>0:
                self.rows.append((driving_end+s["stop_duration_s"],0.,grade))
            self.legs.append(dict(segment=index+1,start_s=start,end_s=self.rows[-1][0],
                driving_duration_s=driving_end-start,distance_km=s["distance_km"],
                target_speed_kph=top,acceleration_limit_mps2=accel,braking_limit_mps2=brake,
                stop_duration_s=s["stop_duration_s"]))
        self.times=[r[0] for r in self.rows]
        self.duration_s=self.times[-1]
        self.distance_km=sum(s["distance_km"] for s in segments)
        if self.duration_s>86400:
            raise ConfigError("전체 주행·정차 계획은 24시간 이내로 입력하세요.")

    def at(self,elapsed_s,duration_s=None):
        t=min(self.times[-1],max(0,elapsed_s))
        i=min(len(self.rows)-2,max(0,bisect.bisect_right(self.times,t)-1))
        a,b=self.rows[i],self.rows[i+1]
        w=(t-a[0])/(b[0]-a[0])
        return a[1]+w*(b[1]-a[1]),a[2]

    def conditions_at(self,*_):
        return {}

    def next_event_after(self,elapsed):
        i=bisect.bisect_right(self.times,elapsed+1e-8)
        return self.times[i] if i<len(self.times) else self.duration_s
