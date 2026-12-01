"""Independent reanchor control/state-preservation audit; no DFN integration."""
import copy
from types import MethodType,SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from echem.checkpoint import content_hash
from echem.m50t_rom import ROMDomain,ROMDomainError
from echem.m50t_rom_reanchor import ReanchoredDFNROM


class AnalyticLocal:
    """Two decaying memory coordinates with exact current-counted Ah."""
    def __init__(self,time=0.,anchor=0.,memory=None,counters=None):
        self.domain=ROMDomain(max_horizon_s=1.)
        self.initial_soc=.6;self.nominal_capacity_ah=5.
        self._anchor_soc=.6;self._anchor_temperature=25.
        self._anchor_retention=1.;self._anchor_extra_r=0.
        self._time=time;self._anchor_time=anchor
        self.memory=np.array([.2,-.1] if memory is None else memory,float)
        self._counters=copy.deepcopy(counters) if counters is not None else dict(
            accepted_steps=0,net_discharge_ah=0.,charge_ah=0.,discharge_ah=0.,throughput_ah=0.)
        self._revision=0;self._issued={};self._fingerprint_sha256="origin"
        self._nd=2;self._input_names=("ambient","area","resistance","current")
        self._inputs=dict(ambient=298.15,area=1.,resistance=0.,current=0.)
        self._f=lambda y,u:np.array([-.1*y[0],.2])
        self._jac=lambda y,u:(np.zeros((2,3)),np.array([[.2,.3,1.]]))

    @property
    def state(self):
        return dict(time_s=self._time,voltage_v=3.8+.01*self.memory[0],temperature_c=25.,
            reference_soc=self.initial_soc-self._counters["net_discharge_ah"]/self.nominal_capacity_ah,
            lithium_inventory_mol=.5,counters=copy.deepcopy(self._counters),latent_memory=self.memory.tolist())

    def _u_array(self):return np.array([self._inputs[k] for k in self._input_names])
    def reconstruct_full_state(self):return np.r_[self.memory,.4]

    def preview_step(self,dt,current,ambient,**kwargs):
        if self._time+dt-self._anchor_time>self.domain.max_horizon_s+1e-10:
            raise ROMDomainError("local horizon")
        decay=np.exp(-np.array([1.,1/3])*dt)
        memory=decay*self.memory+np.array([.2,.1])*current*(1-decay)
        counters=copy.deepcopy(self._counters);ah=current*dt/3600
        counters["accepted_steps"]+=1;counters["net_discharge_ah"]+=ah
        counters["charge_ah"]+=max(-ah,0.);counters["discharge_ah"]+=max(ah,0.);counters["throughput_ah"]+=abs(ah)
        candidate=dict(owner=self,revision=self._revision,memory=memory,counters=counters,
            time_s=self._time+dt,mean_temperature_c=25.,mean_heat_to_boundary_w=.01)
        candidate["token"]=object();self._issued[candidate["token"]]=self._digest(candidate)
        return candidate

    def _digest(self,c):return content_hash(dict(memory=c["memory"].tolist(),counters=c["counters"],time_s=c["time_s"]))
    def preview_state(self,c):
        if (c["owner"] is not self or c["revision"]!=self._revision
                or self._issued.get(c["token"])!=self._digest(c)):
            raise ValueError("stale or modified analytic trial")
        return dict(self.state,time_s=c["time_s"],counters=copy.deepcopy(c["counters"]),latent_memory=c["memory"].tolist())
    def commit_preview(self,c):
        self.preview_state(c);self.memory=c["memory"].copy();self._counters=copy.deepcopy(c["counters"])
        self._time=c["time_s"];self._revision+=1;self._issued.clear();return self.state
    def runtime_snapshot(self):return (self.memory.copy(),copy.deepcopy(self._counters),self._time,self._revision)
    def restore_runtime(self,s):self.memory=s[0].copy();self._counters=copy.deepcopy(s[1]);self._time=s[2];self._revision=s[3];self._issued.clear()


def wrapper(local=None):
    obj=ReanchoredDFNROM.__new__(ReanchoredDFNROM)
    obj.local=local or AnalyticLocal();obj._active_source=SimpleNamespace(owned=True)
    obj._origin_time=0.;obj._global_horizon_s=10.;obj._revision=0;obj._reanchors=[];obj._issued={}
    obj._options={};obj._origin_fingerprint={"physics":"analytic_fixed"}
    obj._origin_fingerprint_sha256=content_hash(obj._origin_fingerprint)
    return obj


def install_control_reanchor(obj):
    calls=[]
    def reanchor(self):
        old=self.local;calls.append(old._time)
        new=AnalyticLocal(old._time,old._time,old.memory,old._counters)
        new._anchor_soc=old.state["reference_soc"]
        new._fingerprint_sha256="reanchored"
        return new,SimpleNamespace(owned=True),dict(time_s=old._time,state_basis="decoded_ROM_approximate",
            previous_ROM_fingerprint_sha256=old._fingerprint_sha256,new_ROM_fingerprint_sha256="reanchored")
    obj._new_anchor=MethodType(reanchor,obj)
    return calls


class ReanchorAuditTests(unittest.TestCase):
    def test_material_current_ambient_and_global_limits_reject_before_reanchor(self):
        obj=wrapper();calls=install_control_reanchor(obj);before=copy.deepcopy(obj.state)
        probes=[((1.,.5,25.),dict(capacity_retention=.98)),((1.,.5,25.),dict(extra_resistance_ohm=.001)),
                ((1.,4.,25.),{}),((1.,.5,30.),{}),((11.,.5,25.),{})]
        for args,kwargs in probes:
            with self.subTest(args=args,kwargs=kwargs),self.assertRaises(ROMDomainError):obj.preview_step(*args,**kwargs)
            self.assertEqual(obj.state,before)
        self.assertEqual(calls,[])

    def test_abandoned_reanchor_preview_does_not_reset_or_advance_state(self):
        obj=wrapper(AnalyticLocal(time=1.));install_control_reanchor(obj)
        before=copy.deepcopy(obj.state);old=obj.local
        candidate=obj.preview_step(1.,.5,25.)
        self.assertEqual(obj.state,before);self.assertIs(obj.local,old)
        np.testing.assert_array_equal(candidate["local"].memory,old.memory)
        self.assertEqual(candidate["local"]._counters,old._counters)
        self.assertEqual(len(obj._reanchors),0)

    def test_reanchor_commit_preserves_memory_instead_of_resetting_it(self):
        obj=wrapper(AnalyticLocal(time=1.));calls=install_control_reanchor(obj)
        original=obj.local.memory.copy();current=.5
        expected=np.exp(-np.array([1.,1/3]))*original+np.array([.2,.1])*current*(1-np.exp(-np.array([1.,1/3])))
        obj.step(1.,current,25.)
        np.testing.assert_allclose(obj.local.memory,expected,atol=1e-15)
        self.assertEqual(obj.state["time_s"],2.);self.assertEqual(calls,[1.])
        self.assertEqual(obj.state["counters"]["accepted_steps"],1)
        self.assertAlmostEqual(obj.state["counters"]["discharge_ah"],current/3600)
        self.assertEqual(obj.state["rom_reanchor_count"],1)

    def test_runtime_restore_rewinds_reanchor_lineage_and_invalidates_candidates(self):
        obj=wrapper(AnalyticLocal(time=1.));install_control_reanchor(obj)
        before=copy.deepcopy(obj.state);snapshot=obj.runtime_snapshot()
        stale=obj.preview_step(1.,.5,25.);obj.commit_preview(stale)
        obj.restore_runtime(snapshot)
        self.assertEqual(obj.state,before);self.assertEqual(len(obj._reanchors),0)
        with self.assertRaises(ValueError):obj.commit_preview(stale)
        self.assertEqual(obj.state,before)

    def test_modified_wrapper_heat_or_receipt_cannot_commit(self):
        obj=wrapper(AnalyticLocal(time=1.));install_control_reanchor(obj);before=copy.deepcopy(obj.state)
        for field in ("mean_heat_to_boundary_w","reanchor_receipt"):
            candidate=obj.preview_step(1.,.5,25.)
            if field=="mean_heat_to_boundary_w":candidate[field]+=1.
            else:candidate[field]["time_s"]+=1.
            with self.subTest(field=field),self.assertRaises(ValueError):obj.commit_preview(candidate)
            self.assertEqual(obj.state,before)

    def test_actual_new_anchor_transfers_complete_differential_memory_and_derivative(self):
        obj=wrapper(AnalyticLocal(time=1.));old=obj.local;captured={}
        def clone(descriptor):captured.update(copy.deepcopy(descriptor));return descriptor
        obj._clone=clone
        def construct(source,**kwargs):
            new=AnalyticLocal(source["time_s"],source["time_s"],source["y"][:2],source["counters"])
            new._fingerprint_sha256="new";return new
        before=copy.deepcopy(obj.state)
        with patch("echem.m50t_rom_reanchor.LocalDFNROM.from_cell",side_effect=construct):
            new,source,receipt=obj._new_anchor()
        np.testing.assert_array_equal(captured["y"],old.reconstruct_full_state())
        expected_f=np.array([-.1*old.memory[0],.2])
        expected_zdot=-np.array([.2,.3])@expected_f
        np.testing.assert_allclose(captured["yp"],np.r_[expected_f,expected_zdot])
        self.assertEqual(receipt["max_differential_state_change"],0.)
        self.assertEqual(receipt["lithium_inventory_change_mol"],0.)
        self.assertEqual(obj.state,before)

    def test_real_new_anchor_rejects_a_hidden_memory_reset_atomically(self):
        obj=wrapper(AnalyticLocal(time=1.));obj._clone=lambda descriptor:descriptor
        before=copy.deepcopy(obj.state)
        def reset(source,**kwargs):
            new=AnalyticLocal(source["time_s"],source["time_s"],[0.,0.],source["counters"])
            new._fingerprint_sha256="bad_reset";return new
        with patch("echem.m50t_rom_reanchor.LocalDFNROM.from_cell",side_effect=reset):
            with self.assertRaisesRegex(ROMDomainError,"continuity"):obj._new_anchor()
        self.assertEqual(obj.state,before)

    def test_clone_uses_owned_descriptor_even_after_original_teacher_moves(self):
        obj=wrapper();model=SimpleNamespace(len_rhs_and_alg=3)
        teacher=SimpleNamespace(simulation=SimpleNamespace(built_model=model),_accepted_solution="teacher_future",
            _inputs={"future":1},_counters={"future":1},_fingerprint={"future":1})
        obj._origin=teacher
        descriptor=dict(y=[.2,-.1,.4],yp=[-.02,.2,-.056],time_s=1.,
            inputs=dict(ambient=298.15,area=1.,resistance=0.,current=.5),counters={"accepted_steps":7},fingerprint={"physics":"frozen"})
        class Solution:
            def __init__(self,times,ys,model,inputs,all_yps):
                self.t=times[0];self.all_ys=ys;self.all_yps=all_yps
        with patch("echem.m50t_rom_reanchor.pybamm.Solution",Solution):cloned=obj._clone(descriptor)
        self.assertEqual(teacher._accepted_solution,"teacher_future")
        np.testing.assert_array_equal(cloned._accepted_solution.all_ys[-1].reshape(-1),descriptor["y"])
        descriptor["inputs"]["current"]=99.;descriptor["counters"]["accepted_steps"]=99
        self.assertEqual(cloned._inputs["current"],.5)
        self.assertEqual(cloned._counters["accepted_steps"],7)


if __name__=="__main__":unittest.main()
