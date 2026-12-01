"""Deterministic batch-ROM math/transaction checks; no DFN is built or solved.

The cell-shaped fixture is a small analytic CasADi system. Its nonlinear
algebraic equations exercise masked Newton and independent line searches;
passing is an implementation contract, not battery-model validation.
"""
import copy
from collections import OrderedDict
import hashlib
import unittest

import casadi
import numpy as np

from echem.checkpoint import content_hash,seal_checkpoint
from echem.engine import CURRENT_INPUT,AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT
from echem.m50t_rom import LocalDFNROM,ROMDomain,ROMDomainError,zoh_transition
from echem.m50t_rom_batch import BatchedLocalDFNROM,batch_zoh_transition


def analytic_rom_rows(count=8):
    """Shared symbolic equations, but distinct row anchors/operators/history."""
    u=casadi.MX.sym("toy_inputs",4);y=casadi.MX.sym("toy_state",6);t=casadi.MX.sym("toy_time")
    names=(CURRENT_INPUT,AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT)
    f=casadi.Function("toy_rom_f",[y,u],[casadi.vertcat(
        0.,-.01*u[0],-.01*(y[2]-u[1])+.001*u[0]**2,0.)])
    residual=casadi.vertcat(y[4]+y[4]**3-.01*u[0]-u[3],
        y[5]+.1*y[5]**3-.001*u[2])
    g=casadi.Function("toy_rom_g",[y,u],[residual])
    jac=casadi.Function("toy_rom_g_jac",[y,u],[casadi.jacobian(residual,y)[:,4:]])
    inventory=casadi.Function("toy_rom_inventory",[y,u],[casadi.vertcat(y[0],.3*y[0],.5*y[0],.2*y[0])])
    stoichiometry=casadi.Function("toy_rom_stoichiometry",[y,u],[casadi.DM([.3,.4,.3,.4,.6,.7])])
    observer=casadi.Function("toy_rom_observer",[t,y,u],[casadi.vertcat(
        4.-.1*u[0]+y[4]+.01*(y[1]-.6),y[2],y[1],1000.+y[3],1000.+y[3])])
    result=[]
    for index in range(count):
        rom=LocalDFNROM.__new__(LocalDFNROM)
        rom.domain=ROMDomain();rom._nd=4;rom._na=2
        rom._basis=np.eye(4)[:,1:3];rom._a=np.diag([-.1-.001*index,-.01])
        rom._anchor_x=np.array([1.,.6,298.15,0.]);rom._scale=np.maximum(np.abs(rom._anchor_x),1.)
        rom._f=f;rom._g=g;rom._g_jac=jac;rom._inventory=inventory
        rom._stoichiometry=stoichiometry;rom._observer=observer
        rom._input_names=names;rom._indices={name:j for j,name in enumerate(names)}
        rom.nominal_capacity_ah=4.9+.02*index;rom.base_interfaces=1.+.01*index
        rom.base_contact_ohm=.001;rom.thermal_boundary_conductance_w_k=1.+.02*index
        rom.initial_soc=.6;rom._anchor_time=rom._time=0.;rom._anchor_soc=.6;rom._anchor_temperature=25.
        rom._anchor_retention=1.-.001*index;rom._anchor_extra_r=.0002*index
        rom._u0=np.array([1.,298.15,rom.base_interfaces*rom._anchor_retention,
            rom.base_contact_ohm+rom._anchor_extra_r])
        rom._anchor_z=rom._consistent(rom._anchor_x,rom._u0,np.zeros(2))
        rom._anchor_inventory=np.array([1.,.3,.5,.2]);rom._z=np.zeros(2)
        rom._inputs=dict(zip(names,[0.,298.15,rom._u0[2],rom._u0[3]]))
        rom._counters=dict(accepted_steps=0,net_discharge_ah=0.,discharge_ah=0.,charge_ah=0.,throughput_ah=0.)
        rom._voltage_min_v=2.;rom._voltage_max_v=5.
        rom._soc_definition={"x_0":0.,"x_100":1.};rom._has_stoichiometry=True
        rom._fingerprint_sha256=hashlib.sha256(("analytic-row-"+str(index)).encode()).hexdigest()
        rom._state_cache=None;rom._transitions=OrderedDict();rom._forcing_cache=OrderedDict()
        rom._candidate_receipts=OrderedDict();rom._preview_epoch=rom._revision=0
        result.append(rom)
    return result


class BatchROMTests(unittest.TestCase):
    def setUp(self):
        self.roms=analytic_rom_rows()
        self.batch=BatchedLocalDFNROM(self.roms)
        self.q=np.array([rom._anchor_retention for rom in self.roms])
        self.resistance=np.array([rom._anchor_extra_r for rom in self.roms])
        self.offsets=np.linspace(-.1,.1,len(self.roms))

    def preview(self,currents=None):
        return self.batch.preview_step(1.,self.offsets if currents is None else currents,25.,
            capacity_retention=self.q,extra_resistance_ohm=self.resistance)

    def test_stacked_transition_and_interval_average_match_individual_maps(self):
        operators=np.stack([np.array([[-.1-.01*j,.02],[0.,-.3]]) for j in range(8)])
        for dt in (.25,1.,3.):
            maps=batch_zoh_transition(operators,dt)
            for row,operator in enumerate(operators):
                for batched,scalar in zip(maps,zoh_transition(operator,dt),strict=True):
                    np.testing.assert_allclose(batched[row],scalar,rtol=0,atol=1e-13)

    def test_six_mixed_histories_keep_distinct_states_and_match_individual_roms(self):
        initial_sources=[content_hash(rom.checkpoint()) for rom in self.roms]
        another=BatchedLocalDFNROM(self.roms)
        self.assertEqual(initial_sources,[content_hash(rom.checkpoint()) for rom in self.roms])
        for base in (.5,-1.5,2.,0.,-.75,1.25):
            currents=base+self.offsets;reference=[];heat=[]
            for rom,current,q,r in zip(self.roms,currents,self.q,self.resistance,strict=True):
                trial=rom.preview_step(1.,float(current),25.,capacity_retention=float(q),extra_resistance_ohm=float(r))
                heat.append(trial["mean_heat_to_boundary_w"]);reference.append(rom.commit_preview(trial))
            source_hashes=[content_hash(rom.checkpoint()) for rom in self.roms]
            trial=self.preview(currents);np.testing.assert_allclose(trial["mean_heat_to_boundary_w"],heat,rtol=0,atol=1e-12)
            state=self.batch.commit_preview(trial)
            self.assertEqual(source_hashes,[content_hash(rom.checkpoint()) for rom in self.roms])
            for name in ("time_s","cell_current_a","voltage_v","temperature_c","reference_soc",
                    "soc_electrode_reference","lithium_inventory_mol","negative_lithium_inventory_mol",
                    "positive_lithium_inventory_mol","electrolyte_lithium_inventory_mol"):
                np.testing.assert_allclose(state[name],[row[name] for row in reference],rtol=0,atol=1e-11)
            for name,values in state["counters"].items():
                np.testing.assert_allclose(values,[row["counters"][name] for row in reference],rtol=0,atol=1e-14)
            np.testing.assert_allclose(self.batch._z,np.stack([rom._z for rom in self.roms]),rtol=0,atol=1e-13)
        self.assertGreater(float(np.max(np.ptp(self.batch._z,axis=0))),1e-8)
        np.testing.assert_allclose(self.batch.reconstruct_full_states(),
            np.stack([rom.reconstruct_full_state() for rom in self.roms]),rtol=0,atol=1e-11)
        np.testing.assert_array_equal(another._z,np.zeros_like(another._z))

    def test_masked_newton_has_zero_and_varying_iteration_and_backtrack_rows(self):
        # Deliberately large analytic targets exercise nonlinear line searches;
        # these are kernel inputs, not purported physical battery parameters.
        first=np.array([0.,.001,.1,1.,3.,10.,-.5,-4.])
        second=np.array([0.,1.,3.,.001,-2.,.1,8.,-.1])
        u=self.batch._u0.copy();u[:,0]=0.
        u[:,3]=first+first**3;u[:,2]=(second+.1*second**3)/.001
        guess=np.zeros((8,2));before=guess.copy()
        solved=self.batch._consistent(self.batch._anchor_x,u,guess)
        np.testing.assert_allclose(solved,np.column_stack((first,second)),rtol=0,atol=1e-9)
        np.testing.assert_array_equal(guess,before)
        iterations=self.batch.last_kernel_statistics["newton_iterations"]
        trials=self.batch.last_kernel_statistics["line_search_trials"]
        self.assertEqual(iterations[0],0)
        self.assertGreater(len(set(iterations)),2)
        self.assertTrue(any(backtracks>steps for backtracks,steps in zip(trials,iterations,strict=True)))

    def test_one_singular_algebraic_row_rejects_every_row_without_commit(self):
        before=content_hash(self.batch.checkpoint())
        y=casadi.MX.sym("singular_y",6);u=casadi.MX.sym("singular_u",4)
        jacobian=self.batch._functions["_g_jac"](y,u)
        singular=casadi.if_else(u[0]>.0995,casadi.DM.zeros(2,2),jacobian)
        self.batch._functions["_g_jac"]=casadi.Function("one_singular_row",[y,u],[singular])
        self.batch._maps.clear()
        with self.assertRaises(ROMDomainError):self.preview()
        self.assertEqual(content_hash(self.batch.checkpoint()),before)
        np.testing.assert_array_equal(self.batch._z,np.zeros_like(self.batch._z))

    def test_each_row_uses_its_own_current_retention_and_resistance_domain(self):
        before=content_hash(self.batch.checkpoint())
        for field in ("current","retention","contact"):
            current=self.offsets.copy();q=self.q.copy();r=self.resistance.copy()
            if field=="current":current[-1]=4.
            elif field=="retention":q[-1]-=.001
            else:r[-1]+=.001
            with self.subTest(field=field),self.assertRaises(ROMDomainError):
                self.batch.step(1.,current,25.,capacity_retention=q,extra_resistance_ohm=r)
            self.assertEqual(content_hash(self.batch.checkpoint()),before)
        # Copying the first row's apparently valid values onto all rows is wrong.
        with self.assertRaises(ROMDomainError):
            self.batch.step(1.,self.offsets,25.,capacity_retention=float(self.q[0]),extra_resistance_ohm=float(self.resistance[0]))
        self.assertEqual(content_hash(self.batch.checkpoint()),before)

    def test_modified_forged_and_stale_candidates_cannot_commit(self):
        before=content_hash(self.batch.checkpoint());trial=self.preview()
        trial["z"][0,0]+=1e-12
        with self.assertRaises(ValueError):self.batch.commit_preview(trial)
        self.assertEqual(content_hash(self.batch.checkpoint()),before)
        forged=dict(self.preview());forged["token"]=object()
        with self.assertRaises(ValueError):self.batch.commit_preview(forged)
        self.assertEqual(content_hash(self.batch.checkpoint()),before)
        stale=self.preview();self.batch.restore_runtime(self.batch.runtime_snapshot())
        with self.assertRaises(ValueError):self.batch.commit_preview(stale)
        self.assertEqual(content_hash(self.batch.checkpoint()),before)
        leaked=self.batch.state;leaked["voltage_v"][0]=-100.
        self.assertEqual(content_hash(self.batch.checkpoint()),before)

    def test_checkpoint_restart_is_exact_and_invalid_one_row_restore_is_atomic(self):
        self.batch.commit_preview(self.preview())
        saved=self.batch.checkpoint();expected=self.batch.state
        self.batch.commit_preview(self.preview(self.offsets+.1))
        self.batch.restore_checkpoint(saved)
        self.assertEqual(self.batch.checkpoint(),saved)
        np.testing.assert_array_equal(self.batch.state["voltage_v"],expected["voltage_v"])
        before=content_hash(saved)
        for field in ("contact","counter","identity"):
            bad=copy.deepcopy(saved)
            if field=="contact":bad["state"]["inputs"][-1][self.batch._indices[CONTACT_INPUT]]+=.001
            elif field=="counter":bad["state"]["counters"][-1][2]=-1.
            else:bad["fingerprint_sha256"]="foreign-row-order"
            bad=seal_checkpoint(bad)
            with self.subTest(field=field),self.assertRaises(ValueError):self.batch.restore_checkpoint(bad)
            self.assertEqual(content_hash(self.batch.checkpoint()),before)

    def test_graph_dimension_and_non_rom_rows_are_rejected(self):
        with self.assertRaises(ValueError):BatchedLocalDFNROM([object()])
        wrong=copy.copy(self.roms[-1]);wrong._z=np.zeros(3)
        with self.assertRaisesRegex(ValueError,"dimensions"):BatchedLocalDFNROM(self.roms[:-1]+[wrong])
        wrong=copy.copy(self.roms[-1]);y=casadi.MX.sym("different_y",6);u=casadi.MX.sym("different_u",4)
        wrong._g=casadi.Function("different_graph",[y,u],[self.roms[-1]._g(y,u)+1e-6])
        with self.assertRaisesRegex(ValueError,"graph"):BatchedLocalDFNROM(self.roms[:-1]+[wrong])


if __name__=="__main__":unittest.main()
