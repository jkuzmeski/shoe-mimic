"""Graphed collection (``collect_graph``) for the active v45-2b MuJoCo-Warp simulator stack."""

from __future__ import annotations

import copy
import gc
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from muscle_supermimic.tasks.tracking.mdp.heads import StepCtx, flatten_body
from muscle_supermimic.tasks.tracking.mdp.metabolics import BASAL_COEFF_W_KG

if TYPE_CHECKING:
    from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner

STATS = ("r", "r_terms", "ep_len", "ep_ret", "term", "done")
SHOE_STATS = ("invalid_transitions", "force_limited_steps", "mtp_stop_steps")


@contextmanager
def _headless_tendon():
    """Skip visualization-only ``_spatial_tendon_wrap`` during headless MuJoCo-Warp collection."""
    import mujoco_warp as mjwarp
    import mujoco_warp._src.smooth as sm
    import warp as wp

    if not all(hasattr(sm, k) for k in ("_joint_tendon", "_spatial_site_tendon", "_spatial_geom_tendon")):
        yield
        return
    orig_sm, orig_top = sm.tendon, mjwarp.tendon

    def _tendon_no_wrap_vis(m, d):
        if not m.ntendon:
            return
        d.ten_length.zero_()
        d.ten_J.zero_()
        if m.wrap_jnt_adr.size > 0:
            wp.launch(
                sm._joint_tendon,
                dim=(d.nworld, m.wrap_jnt_adr.size),
                inputs=[
                    m.jnt_qposadr, m.jnt_dofadr, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind,
                    m.wrap_objid, m.wrap_prm, m.tendon_jnt_adr, m.wrap_jnt_adr, d.qpos,
                ],
                outputs=[d.ten_J, d.ten_length],
            )
        if m.wrap_site_pair_adr.size > 0:
            wp.launch(
                sm._spatial_site_tendon,
                dim=(d.nworld, m.wrap_site_pair_adr.size),
                inputs=[
                    m.body_parentid, m.body_rootid, m.body_dofnum, m.body_dofadr, m.site_bodyid,
                    m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind, m.wrap_objid,
                    m.tendon_site_pair_adr, m.wrap_site_pair_adr, m.wrap_pulley_scale,
                    d.site_xpos, d.subtree_com, d.cdof,
                ],
                outputs=[d.ten_J, d.ten_length],
            )
        if m.wrap_geom_adr.size > 0:
            wrap_geom_xpos = wp.empty((d.nworld, m.nwrap), dtype=wp.spatial_vector)
            wp.launch(
                sm._spatial_geom_tendon,
                dim=(d.nworld, m.wrap_geom_adr.size),
                inputs=[
                    m.body_parentid, m.body_rootid, m.body_dofnum, m.body_dofadr,
                    m.geom_bodyid, m.geom_size, m.site_bodyid,
                    m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind,
                    m.wrap_type, m.wrap_objid, m.wrap_prm,
                    m.tendon_geom_adr, m.wrap_geom_adr, m.wrap_pulley_scale,
                    d.geom_xpos, d.geom_xmat, d.site_xpos, d.subtree_com, d.cdof,
                ],
                outputs=[d.ten_J, d.ten_length, wrap_geom_xpos],
            )

    sm.tendon = mjwarp.tendon = _tendon_no_wrap_vis
    try:
        yield
    finally:
        sm.tendon, mjwarp.tendon = orig_sm, orig_top


class Collector:
    def __init__(self, runner: SuperMimicRunner, warmup: int = 3, overlap: bool = False):
        import mujoco_warp as mjwarp

        r, u, cmd = runner, runner.uenv, runner.cmd
        c = r.cfg
        assert c.no_sync, "collect_graph requires no_sync=True"
        assert cmd.cfg.bin_fix, "collect_graph requires bin_fix=True"
        assert not u.cfg.auto_reset and cmd.f_cap is None
        assert not u.event_manager.available_modes, "collect_graph: events are not reproduced"
        self.r, self.u, self.cmd, self.mjwarp = r, u, cmd, mjwarp
        self.sim = sim = u.sim
        d = sim.data
        self.qpos, self.qvel, self.act, self.ctrl = (getattr(d, k)._tensor for k in ("qpos", "qvel", "act", "ctrl"))
        self.reset_mask = sim._reset_mask._tensor
        self.ctrl_ids = cmd.robot.indexing.ctrl_ids.long()
        am = u.action_manager
        self.a_last, self.a_prev = am.action.clone(), am.prev_action.clone()
        self.imp_state = torch.zeros(u.num_envs, r.imp_state_dim, device=r.device) if r.imp_state_dim else None
        use_corr = bool(c.impedance_action and c.action_noise > 0.0 and c.action_noise_tau > 0.0)
        self.noise_state = torch.zeros(u.num_envs, r.action_dim, device=r.device) if use_corr else None
        self.fail_terms = [(fn, {k: v for k, v in p.items() if k != "soft_width"}) for fn, p in r.fail_terms]
        tm = u.termination_manager
        self.time_outs = [(tc.func, tc.params) for tc in tm._term_cfgs if tc.time_out]
        self.touch = cmd.read_state()[7].clone()
        self.L_geo = self.lm_geo = None
        if r.stateful_tendon_power:
            S0 = cmd.read_state(fresh_touch=True)
            self.L_geo = r.heads.geo.lengths(S0[4]).clone()
            self.lm_geo = r.heads.metabolics.init_fiber_length(self.L_geo).clone()
        self.cuda = str(r.device).startswith("cuda")
        self.decimation = int(u.cfg.decimation)
        self.warmup, self.calls, self.graph, self.out = warmup, 0, None, None
        self.pre_graph = self.substep_graph = self.post_graph = None
        self._pre_out = self._wp_graphs = None
        self.overlap = overlap
        assert not overlap or self.cuda, "overlap_collect needs a GPU"
        names = ("in_norm", "out_norm", "inc_norm", "touch_norm")
        if c.wm_contact_head:
            names += ("contact_in_norm", "contact_norm") + (("contact_res_norm",) if r.wm.contact_residual else ())
        self.pi = copy.deepcopy(r.pi) if overlap else r.pi
        self.norms = {k: copy.deepcopy(getattr(r.wm, k)) if overlap else getattr(r.wm, k) for k in names}
        if overlap:
            self.pi.requires_grad_(False)
            self._params = (list(self.pi.parameters()), list(r.pi.parameters()))
            mine = [self.pi.obs_norm, self.pi.goal_norm] + [self.norms[k] for k in names]
            theirs = [r.pi.obs_norm, r.pi.goal_norm] + [getattr(r.wm, k) for k in names]
            self._norm_bufs = ([b for n in mine for b in n.buffers()], [b for n in theirs for b in n.buffers()])
            gen = torch.cuda.default_generators[torch.device(r.device).index or 0]
            self.rng = gen.clone_state()
            self.rng.manual_seed(int(torch.randint(0, 2**62, ())))
            self.stream = torch.cuda.Stream(device=r.device)

    @torch.no_grad()
    def pull_policy(self):
        if self.overlap:
            torch._foreach_copy_(*self._params)

    @torch.no_grad()
    def push_norms(self):
        if self.overlap:
            torch._foreach_copy_(self._norm_bufs[1], self._norm_bufs[0])

    def _step_pre(self):
        r, u, cmd = self.r, self.u, self.cmd
        c = r.cfg
        S = cmd.read_state(fresh_touch=True)[:7] + (self.touch.clone(),)
        f = cmd.f.clone()
        ep_step = u.episode_length_buf.clone()
        ctx = StepCtx(S, f, self.a_last, self.a_prev)
        ctx.cache.update(cmd._shared_obs(S))
        obs, goal = r.obs_policy.assemble(ctx), r.obs_goal.assemble(ctx)
        self.pi.obs_norm.update(obs)
        self.pi.goal_norm.update(goal)
        raw_noise = r.step_explore_noise(self.noise_state)
        next_imp = None
        if self.imp_state is not None:
            a, next_imp = r.map_action(
                self.pi, obs, goal, S, f, noise=c.action_noise, imp_state=self.imp_state, return_imp_state=True,
                raw_noise=raw_noise,
            )
        else:
            a = r.map_action(self.pi, obs, goal, S, f, noise=c.action_noise, raw_noise=raw_noise)
        self.ctrl[:, self.ctrl_ids] = a
        if cmd.shoe_contact is not None:
            cmd.shoe_contact.begin_step()
        if cmd.compliant_tendons is not None:
            cmd.compliant_tendons.begin_step()
        wm = r.wm
        fk_cache = None if (wm.contact_head and wm._foot_all) else ctx.cache.get("fk")
        return S, f, ep_step, a, next_imp, raw_noise, fk_cache

    def _step_substep(self) -> None:
        r, cmd, mjwarp, sim = self.r, self.cmd, self.mjwarp, self.sim
        if cmd.shoe_contact is not None or cmd.compliant_tendons is not None:
            mjwarp.step1(sim.wp_model, sim.wp_data)
            if cmd.compliant_tendons is not None:
                cmd.compliant_tendons.clear_qfrc()
            if cmd.shoe_contact is not None:
                cmd.shoe_contact.apply(scoped=True, sync_kinematics=False, record_end_of_step=False)
            if cmd.compliant_tendons is not None:
                cmd.compliant_tendons.apply(scoped=True, sync_tendons=False, clear_qfrc=False)
            mjwarp.step2(sim.wp_model, sim.wp_data)
            if r.guard_passive and cmd.shoe_contact is not None:
                cmd.shoe_contact.finish_substep(scoped=True)
        else:
            mjwarp.step(sim.wp_model, sim.wp_data)

    def _step_post(self, pre_out) -> dict:
        r, u, cmd, mjwarp = self.r, self.u, self.cmd, self.mjwarp
        c, heads, m, sim = r.cfg, r.heads, cmd.motion, self.sim
        S, f, ep_step, a, next_imp, raw_noise, fk_cache = pre_out
        if cmd.shoe_contact is not None:
            cmd.shoe_contact.record_end_of_step()
        u.episode_length_buf.add_(1)

        S1 = cmd.read_state(fresh_touch=True)
        valid = None
        if r.guard_passive:
            S1, valid = cmd.shoe_contact.clean_transition(S, S1)
        tctx = StepCtx(S1, torch.minimum(f + 1, m.clip_end[m.clip_id[f]]), a, self.a_last)
        tctx.cache.update(cmd._shared_transition(S1))
        if cmd.shoe_contact is not None:
            tctx.cache["grf_xyz"] = cmd.shoe_contact.step_force_xyz()
        terms = torch.stack(
            [torch.nan_to_num(r.reward_w[i] * fn(heads, tctx, **p), nan=0.0, posinf=0.0, neginf=0.0)
             for i, (fn, _, p) in enumerate(r.reward_terms)],
            -1,
        )
        if valid is not None:
            terms = torch.where(valid[:, None], terms, 0.0)
        rew = terms.sum(-1)
        fail = ~valid if valid is not None else torch.zeros_like(f, dtype=torch.bool)
        for fn, p in self.fail_terms:
            fail = fail | fn(heads, tctx, **p)
        trunc = torch.zeros_like(fail)
        for fn, p in self.time_outs:
            trunc = trunc | fn(u, **p)
        done = fail | trunc

        T = u.episode_length_buf.float()
        cmd.ep_disc_ret.add_((cmd.cfg.gamma ** (T - 1).clamp(min=0)) * rew)
        cmd.ep_ret.add_(rew)
        cmd.f.add_(1)

        wm, nm = r.wm, self.norms
        extra = {}
        if self.imp_state is not None:
            extra["imp_state"] = self.imp_state.clone()
        contact = None
        if c.wm_contact_head:
            contact = cmd.shoe_contact.heading_contact_targets(S[1], include_moments=wm.contact_dim == 16)
            if valid is not None:
                contact = torch.where(valid[:, None], contact, 0.0)
            extra["contact"] = contact
        if valid is not None:
            extra["valid"] = valid
            a = torch.where(valid[:, None], a, 0.0)
        if self.lm_geo is not None:
            L_curr = heads.geo.lengths(S1[4])
            actual_act, _ = r.muscle.step(S[6], a)
            net, lm_new = heads.metabolics.net_power_from_tendon_step(
                self.L_geo, L_curr, S[6], actual_act, a, self.lm_geo, dt=float(u.step_dt)
            )
            extra["lm"] = self.lm_geo.clone()
            extra["power"] = net + BASAL_COEFF_W_KG
        elif c.human_target is not None:
            actual_act, _ = r.muscle.step(S[6], a)
            extra["power"] = r._power_only(S1[4], S1[5], actual_act, a)
        r.buffer.add_device({
            "s": flatten_body(S), "act": S[6], "touch": S[7], "a": a,
            "s1": flatten_body(S1), "touch1": S1[7], "r": rew, "f": f, "ep_step": ep_step, "done": done, **extra,
        })
        wm.update_norms(S, S1, contact, norms=nm, fk=fk_cache, valid=valid, shoe_id=cmd.env_shoe_id)
        r.ep_ret.add_(rew)

        mx, nd = r.max_step_reward, done.sum()
        Tn = (ep_step + 1).float()
        nan = torch.full((), float("nan"), device=f.device)
        stats = {
            "r": rew.mean() / mx,
            "r_terms": terms.mean(0) / mx,
            "ep_len": torch.where(nd > 0, (Tn * done).sum() / nd.clamp(min=1), nan),
            "ep_ret": torch.where(nd > 0, (cmd.ep_ret / (Tn * mx) * done).sum() / nd.clamp(min=1), nan),
            "term": (fail & done).float().sum(),
            "done": nd.float(),
        }
        if valid is not None:
            stats.update(
                invalid_transitions=(~valid).sum(),
                force_limited_steps=cmd.shoe_contact.force_limited.sum(),
                mtp_stop_steps=cmd.shoe_contact.stop_hit.sum(),
            )

        cmd.finish_episodes_masked(done, fail, u.episode_length_buf)
        r.ep_ret.masked_fill_(done, 0.0)
        self.reset_mask.copy_(done)
        mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
        frames, bins = cmd.sample_frames_masked(done.any())
        cmd.write_reference_state_masked(done, frames, bins, self.qpos, self.qvel, self.act)
        u.episode_length_buf.masked_fill_(done, 0)
        dm = done.unsqueeze(-1)
        self.a_prev.copy_(torch.where(dm, 0.0, self.a_last))
        self.a_last.copy_(torch.where(dm, 0.0, a))
        if self.imp_state is not None:
            self.imp_state.copy_(torch.where(dm, 0.0, next_imp))
        if self.noise_state is not None:
            self.noise_state.copy_(torch.where(dm, 0.0, raw_noise))
        # Digital Shoe reads touch from shoe_contact (already reset above), not MuJoCo contacts;
        # only kinematics + tendon lengths are needed for compliant_tendons.reset.
        if cmd.shoe_contact is None:
            mjwarp.forward(sim.wp_model, sim.wp_data)
        elif cmd.compliant_tendons is not None:
            mjwarp.kinematics(sim.wp_model, sim.wp_data)
            mjwarp.tendon(sim.wp_model, sim.wp_data)
        if cmd.compliant_tendons is not None:
            cmd.compliant_tendons.reset(done, masked=True, scoped=True, sync_tendons=False)
        fresh_S = cmd.read_state(fresh_touch=True)
        self.touch.copy_(torch.where(done.any(), fresh_S[7], S1[7]))
        if self.lm_geo is not None:
            L_after = heads.geo.lengths(fresh_S[4])
            lm_reset = heads.metabolics.init_fiber_length(L_after)
            self.lm_geo.copy_(torch.where(dm, lm_reset, lm_new))
            self.L_geo.copy_(torch.where(dm, L_after, L_curr))
        return stats

    def _step(self) -> dict:
        pre_out = self._step_pre()
        for _ in range(self.decimation):
            self._step_substep()
        return self._step_post(pre_out)

    def _finish_step_host(self) -> None:
        self.r.buffer.advance_host()
        self.cmd._obs_ctx, self.cmd._ctx_step = None, -1
        self.cmd.touch_sensor._invalidate_cache()

    @torch.no_grad()
    def replay_pre(self) -> None:
        self.pre_graph.replay()

    @torch.no_grad()
    def replay_substep(self) -> None:
        self.substep_graph.replay()

    @torch.no_grad()
    def replay_post(self) -> dict:
        self.post_graph.replay()
        self.calls += 1
        self._finish_step_host()
        return self.out

    @torch.no_grad()
    def step(self) -> dict:
        import warp as wp

        self.calls += 1
        if not self.cuda:
            with wp.ScopedDevice(self.sim.wp_device), _headless_tendon():
                out = self._step()
        elif self.calls <= self.warmup:
            with wp.ScopedDevice(self.sim.wp_device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())), _headless_tendon():
                out = self._step()
        else:
            if self.graph is None:
                self._capture()
            self.pre_graph.replay()
            for _ in range(self.decimation):
                self.substep_graph.replay()
            self.post_graph.replay()
            out = self.out
        self._finish_step_host()
        return out

    def _capture(self):
        import warp as wp

        torch.cuda.synchronize()
        gc.collect()
        t0 = time.time()
        pool = torch.cuda.graph_pool_handle()
        cap_stream = self.stream if self.overlap else torch.cuda.Stream(device=self.r.device)
        gen = orig = None
        if self.overlap:
            gen = torch.cuda.default_generators[torch.device(self.r.device).index or 0]
            orig = gen.graphsafe_get_state()
            gen.graphsafe_set_state(self.rng)
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with wp.ScopedDevice(self.sim.wp_device), _headless_tendon():
                ws = wp.stream_from_torch(cap_stream)

                def _cap_one(fn):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=cap_stream, capture_error_mode="thread_local"):
                        with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                            wp.capture_begin(stream=ws, external=True)
                            try:
                                res = fn()
                            finally:
                                wpg = wp.capture_end(stream=ws)
                    return g, wpg, res

                self.pre_graph, wp_pre, self._pre_out = _cap_one(self._step_pre)
                self.substep_graph, wp_sub, _ = _cap_one(self._step_substep)
                self.post_graph, wp_post, self.out = _cap_one(lambda: self._step_post(self._pre_out))
                self._wp_graphs = (wp_pre, wp_sub, wp_post)
                self.graph = self.substep_graph
        finally:
            if gc_was_enabled:
                gc.enable()
            if gen is not None:
                gen.graphsafe_set_state(orig)
        torch.cuda.synchronize()
        print(f"collect_graph: captured 3-stage collection graphs in {time.time() - t0:.1f} s, "
              f"{torch.cuda.memory_reserved() / 1e9:.1f} GB reserved", flush=True)
