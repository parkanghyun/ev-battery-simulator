"""Independent algebraic checks of conservation and dynamic ROM memory maps."""
import unittest
import copy
from collections import OrderedDict
from types import SimpleNamespace

import casadi
import numpy as np
from scipy.linalg import expm
from scipy.sparse import eye

from echem.m50t_rom import (LocalDFNROM,ROMDomain,ROMDomainError,constrained_basis,zoh_transition,
    _SymbolicTemplateCache,_symbolic_template,_INVENTORY_NAMES,_STOICHIOMETRY_NAMES)
from echem.checkpoint import seal_checkpoint
from echem.engine import AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT,CURRENT_INPUT


class ROMPrimitiveTests(unittest.TestCase):
    @staticmethod
    def symbolic_source(label):
        """Tiny algebraic symbolic graph, with no battery construction or solve."""
        class Expression:
            def __init__(self,identifier,function):self.id=identifier;self.function=function
            def to_casadi(self,t,y,inputs):return self.function(y,inputs)
        rhs=Expression(10001,lambda y,u:casadi.vertcat(-u[CURRENT_INPUT],u[CURRENT_INPUT],0.,
            -.1*(y[3]-u[AMBIENT_INPUT]),u[CURRENT_INPUT]/3600,casadi.fabs(u[CURRENT_INPUT])/3600))
        alg=Expression(10002,lambda y,u:y[6]-y[0]+y[1]+u[CONTACT_INPUT]*u[CURRENT_INPUT])
        inventory_functions=[lambda y,u:y[0]+y[1]+y[2],lambda y,u:y[0],lambda y,u:y[1],lambda y,u:y[2]]
        symbols={name:Expression(10100+j,fn) for j,(name,fn) in enumerate(zip(_INVENTORY_NAMES,inventory_functions))}
        for j,name in enumerate(_STOICHIOMETRY_NAMES):
            symbols[name]=Expression(10200+j,lambda y,u,k=j//2:y[k])
        variables=("Volume-averaged cell temperature [K]","Discharge capacity [A.h]","Throughput capacity [A.h]")
        source=SimpleNamespace(len_rhs=6,len_alg=1,concatenated_rhs=rhs,concatenated_algebraic=alg,
            mass_matrix=SimpleNamespace(entries=eye(7,format="csr")),rhs=dict.fromkeys(variables),
            y_slices={name:[slice(j+3,j+4)] for j,name in enumerate(variables)},
            get_processed_variable_or_event=lambda name:symbols[name])
        cell=SimpleNamespace(simulation=SimpleNamespace(built_model=source),
            template=SimpleNamespace(graph_signature=label,input_names=(AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT,CURRENT_INPUT)))
        return cell,Expression

    @staticmethod
    def mock_rom():
        """Analytic cell-shaped plant only for transaction/domain contracts."""
        rom=LocalDFNROM.__new__(LocalDFNROM)
        rom.domain=ROMDomain();rom._a=np.diag([-.5,-1.]);rom._z=np.zeros(2)
        rom._revision=rom._preview_epoch=0
        rom._time=rom._anchor_time=0.;rom._anchor_temperature=25.
        rom._anchor_retention=1.;rom._anchor_extra_r=0.
        rom._input_names=(AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT,CURRENT_INPUT)
        rom._indices={key:j for j,key in enumerate(rom._input_names)}
        rom._u0=np.array([298.15,1.,0.,1.]);rom._inputs=dict(zip(rom._input_names,rom._u0))
        rom._counters=dict(accepted_steps=0,net_discharge_ah=0.,charge_ah=0.,discharge_ah=0.,throughput_ah=0.)
        rom._transitions=OrderedDict();rom._forcing_cache=OrderedDict();rom._candidate_receipts=OrderedDict();rom._state_cache=None
        rom._anchor_x=np.zeros(2);rom._anchor_z=np.zeros(0);rom._basis=np.eye(2);rom._scale=np.ones(2)
        rom._forcing=lambda u:np.array([u[-1]*.1,0.])
        rom._observe=lambda y,u:np.array([3.8,298.15])
        rom._state=lambda z,u,counters,time:dict(time_s=float(time),voltage_v=3.8,temperature_c=25.,
            reference_soc=.6-counters["net_discharge_ah"]/5.,counters=copy.deepcopy(counters))
        rom.thermal_boundary_conductance_w_k=.1;rom._fingerprint_sha256="analytic_transaction_test"
        return rom

    def test_inventory_nullspace_and_protected_electrode_flux_are_preserved(self):
        total=np.array([1.,1.,1.,0.,0.,0.])
        negative=np.array([1.,0.,0.,0.,0.,0.])
        positive=np.array([0.,1.,0.,0.,0.,0.])
        temperature=np.array([0.,0.,0.,1.,0.,0.])
        a=np.diag([-.2,-.3,-.4,-.1,-2.,-4.])
        v,info=constrained_basis(total,[negative,positive,temperature],
            [np.array([-1.,1.,0.,1.,1.,.2])],a,4)
        self.assertLess(np.max(np.abs(total@v)),1e-12)
        self.assertLess(info["orthogonality_residual"],1e-12)
        for force in (np.array([-1.,1.,0.,.4,.8,.3]),np.array([.2,.1,-.3,-.5,.1,2.])):
            projected=v@(v.T@force)
            self.assertAlmostEqual(negative@projected,negative@force,places=12)
            self.assertAlmostEqual(positive@projected,positive@force,places=12)
            self.assertAlmostEqual(temperature@projected,temperature@force,places=12)

    def test_reduction_cannot_discard_protected_states(self):
        with self.assertRaisesRegex(ValueError,"protected"):
            constrained_basis(np.array([1.,1.,0.,0.]),
                [np.array([1.,0.,0.,0.]),np.array([0.,0.,1.,0.])],
                [np.array([0.,0.,0.,1.])],np.eye(4),1)

    def test_rank_deficient_krylov_is_completed_without_changing_existing_directions(self):
        eye=np.eye(6)
        total=eye[0]
        protected=[eye[1]]
        seeds=[eye[2],2.*eye[2]]
        source=np.diag([-1.,-2.,-3.,-9.,-8.,0.])
        basis,diagnostics=constrained_basis(total,protected,seeds,source,5)
        np.testing.assert_array_equal(basis[:,:2],eye[:,1:3])
        np.testing.assert_array_equal(basis.T@basis,np.eye(5))
        np.testing.assert_array_equal(total@basis,np.zeros(5))
        self.assertEqual(diagnostics["actual_order"],5)
        self.assertEqual(diagnostics["krylov_order"],2)
        self.assertEqual(diagnostics["operator_completion"],2)
        self.assertEqual(diagnostics["coordinate_completion"],1)
        replay,replay_diagnostics=constrained_basis(total,protected,seeds,source,5)
        np.testing.assert_array_equal(replay,basis)
        self.assertEqual(replay_diagnostics,diagnostics)

    def test_completion_handles_zero_dynamic_remainder_in_nontrivial_nullspace(self):
        total=np.array([1.,2.,3.,4.,5.,6.])
        protected=np.array([1.,0.,2.,0.,0.,0.])
        basis,diagnostics=constrained_basis(total,[protected],[],np.zeros((6,6)),5)
        np.testing.assert_allclose(basis.T@basis,np.eye(5),atol=1e-13,rtol=0.)
        np.testing.assert_allclose(total@basis,0.,atol=1e-13,rtol=0.)
        direction=protected-total*(total@protected)/(total@total)
        np.testing.assert_allclose(basis[:,0],direction/np.linalg.norm(direction),atol=1e-13,rtol=0.)
        self.assertEqual(diagnostics["operator_completion"],0)
        self.assertEqual(diagnostics["coordinate_completion"],4)

    def test_full_rank_retains_original_basis_order_and_diagnostics(self):
        eye=np.eye(6)
        basis,diagnostics=constrained_basis(eye[0],[eye[1]],eye[2:5],np.eye(6),4)
        np.testing.assert_array_equal(basis,eye[:,1:5])
        self.assertEqual(diagnostics,dict(requested_order=4,actual_order=4,protected_directions=1,
            total_inventory_basis_residual=0.,orthogonality_residual=0.))

    def test_zoh_memory_survives_rest_and_has_semigroup_property(self):
        a=np.array([[-.5,.1],[0.,-.2]])
        initial=np.array([.3,-.4]);forcing=np.array([.6,-.2])
        p,g,mp,mg=zoh_transition(a,2.)
        endpoint=p@initial+g@forcing
        p1,g1,_,_=zoh_transition(a,1.)
        two_steps=p1@(p1@initial+g1@forcing)+g1@forcing
        np.testing.assert_allclose(endpoint,two_steps,rtol=1e-12,atol=1e-12)
        rest=p1@endpoint
        self.assertGreater(np.linalg.norm(rest),.01)
        self.assertFalse(np.array_equal(rest,endpoint))
        augmented=np.zeros((3,3));augmented[:2,:2]=a;augmented[:2,2]=forcing
        expected=expm(augmented*2.)@np.r_[initial,1.]
        np.testing.assert_allclose(endpoint,expected[:2],atol=1e-12)

    def test_zero_eigenvalue_coulomb_mode_and_thermal_average_are_exact(self):
        p,g,mp,mg=zoh_transition(np.zeros((2,2)),3.)
        initial=np.array([.7,25.]);force=np.array([-.001,.02])
        np.testing.assert_allclose(p@initial+g@force,initial+3.*force,atol=1e-14)
        np.testing.assert_allclose(mp@initial+mg@force,initial+1.5*force,atol=1e-14)

    def test_domains_reject_invalid_parameters(self):
        for changes in (dict(max_step_s=0.),dict(current_min_a=4.),dict(soc_radius_fraction=True),
                        dict(max_horizon_s=float("nan"))):
            with self.subTest(changes=changes),self.assertRaises(ValueError):ROMDomain(**changes)

    def test_stale_forged_and_modified_candidates_cannot_commit(self):
        rom=self.mock_rom();before=rom.checkpoint()
        altered=rom.preview_step(.5,1.,25.);altered["z"][0]+=1.
        with self.assertRaisesRegex(ValueError,"modified"):rom.commit_preview(altered)
        self.assertEqual(rom.checkpoint(),before)
        stale=rom.preview_step(.5,1.,25.)
        other=rom.preview_step(.5,-1.,25.);rom.commit_preview(other)
        after=rom.checkpoint()
        with self.assertRaisesRegex(ValueError,"Stale"):rom.commit_preview(stale)
        self.assertEqual(rom.checkpoint(),after)
        snapshot=rom.runtime_snapshot();candidate=rom.preview_step(.5,1.,25.)
        rom.restore_runtime(snapshot)
        with self.assertRaisesRegex(ValueError,"Unrecognized"):rom.commit_preview(candidate)

    def test_checkpoint_validation_and_domain_rejections_are_atomic(self):
        rom=self.mock_rom();rom.step(.5,1.,25.);saved=rom.checkpoint()
        for change in (dict(time_s=1000.),dict(reduced_state=[1.]),dict(fingerprint_sha256="other")):
            broken=dict(saved,**change);broken=seal_checkpoint(broken)
            with self.subTest(change=change),self.assertRaises(ValueError):rom.restore_checkpoint(broken)
            self.assertEqual(rom.checkpoint(),saved)
        for args,kwargs in (((.5,4.,25.),{}),((11.,1.,25.),{}),((.5,1.,30.),{}),
                            ((.5,1.,25.),dict(capacity_retention=.98))):
            with self.subTest(args=args,kwargs=kwargs),self.assertRaises(ROMDomainError):rom.step(*args,**kwargs)
            self.assertEqual(rom.checkpoint(),saved)
        rom.step(.5,-1.,25.);rom.restore_checkpoint(saved)
        self.assertEqual(rom.checkpoint(),saved)

    def test_accepted_state_cache_is_isolated_and_invalidated_on_restore(self):
        rom=self.mock_rom();original=rom._state;calls=[]
        def observed(*args):calls.append(1);return original(*args)
        rom._state=observed
        first=rom.state;rom.state
        self.assertEqual(len(calls),1)
        first["voltage_v"]=0.;first["counters"]["net_discharge_ah"]=100.
        self.assertEqual(rom.state["voltage_v"],3.8)
        self.assertEqual(rom.state["counters"]["net_discharge_ah"],0.)
        snapshot=rom.runtime_snapshot();rom.step(.5,1.,25.);after_step=len(calls)
        rom.state;self.assertEqual(len(calls),after_step)
        rom.restore_runtime(snapshot);rom.state
        self.assertEqual(len(calls),after_step+1)

    def test_symbolic_cache_hits_identical_graph_but_keeps_anchor_evaluations_independent(self):
        cell,_=self.symbolic_source("same_graph_pure_cache_test")
        first,first_info=_symbolic_template(cell)
        second,second_info=_symbolic_template(cell)
        self.assertFalse(first_info["cache_hit"])
        self.assertTrue(second_info["cache_hit"])
        self.assertIs(first["_f"],second["_f"])
        inputs=np.array([298.15,1.,.01,1.])
        a=np.array([.6,.4,.2,298.15,0.,0.,0.])
        b=a.copy();b[3]=300.15
        fa=np.asarray(first["_f"](a,inputs),float)
        fb=np.asarray(second["_f"](b,inputs),float)
        self.assertAlmostEqual(float(fa[3,0]),0.)
        self.assertAlmostEqual(float(fb[3,0]),-.2)
        np.testing.assert_array_equal(a,np.array([.6,.4,.2,298.15,0.,0.,0.]))
        self.assertNotIn("anchor",first);self.assertNotIn("basis",first)
        with self.assertRaises(TypeError):first["_f"]=None

    def test_changed_actual_expression_or_mass_is_not_reused_under_same_claimed_signature(self):
        cell,expression=self.symbolic_source("changed_actual_graph_pure_cache_test")
        original,old_info=_symbolic_template(cell)
        source=cell.simulation.built_model
        source.concatenated_rhs=expression(20001,lambda y,u:casadi.vertcat(-2*u[CURRENT_INPUT],
            2*u[CURRENT_INPUT],0.,-.1*(y[3]-u[AMBIENT_INPUT]),u[CURRENT_INPUT]/3600,casadi.fabs(u[CURRENT_INPUT])/3600))
        changed,changed_info=_symbolic_template(cell)
        self.assertFalse(changed_info["cache_hit"])
        self.assertNotEqual(old_info["cache_key"],changed_info["cache_key"])
        self.assertNotEqual(original["actual_casadi_graph_sha256"],changed["actual_casadi_graph_sha256"])
        source.mass_matrix.entries[0,0]=2.
        mass_changed,mass_info=_symbolic_template(cell)
        self.assertFalse(mass_info["cache_hit"])
        self.assertNotEqual(changed_info["cache_key"],mass_info["cache_key"])

    def test_symbolic_cache_is_bounded_and_uses_least_recently_used_eviction(self):
        cache=_SymbolicTemplateCache(maximum=2);builds=[]
        def get(key):return cache.get_or_build(key,lambda:(builds.append(key) or {"tag":key}))
        get("a");get("b");value,hit=get("a");self.assertTrue(hit)
        get("c");self.assertEqual(set(cache.entries),{"a","c"})
        value,hit=get("b");self.assertFalse(hit)
        self.assertEqual(builds,["a","b","c","b"])


if __name__=="__main__":unittest.main()
