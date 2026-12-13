"""Standalone Streamlit UI for Team 29 MLOps Training Control Plane."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st  # noqa: E402

from tools.training_ops.catalog import (  # noqa: E402
    DEFAULT_MATRIX_PATH,
    HOST_ORDER,
    build_host_run_guide,
    describe_action_button_help,
    describe_next_step_callout,
    evaluate_dependencies,
    load_experiment_matrix,
    resolve_expected_split_shas,
    summarize_mission_and_hosts,
)
from tools.training_ops.models import (  # noqa: E402
    BoardConfig,
    ExperimentMatrix,
    ExperimentSpec,
    HostName,
    MissionAvailabilitySummary,
    RunState,
    TierName,
    utc_now_iso,
    validate_https_url,
    validate_sha40,
    verify_passcode,
)
from tools.training_ops.store import (  # noqa: E402
    BoardStore,
    BoardStoreError,
    ConcurrentUpdateError,
    HFHubBoardStore,
    MemoryBoardStore,
)
from tools.training_ops.validator import (  # noqa: E402
    ManifestValidationError,
    format_whatsapp_update,
    pick_primary_manifest,
    validate_uploaded_manifests,
)


def _get_secret_or_env(key: str) -> str:
    try:
        secret_val = st.secrets.get(key)
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass
    return os.environ.get(key, "").strip()


def _get_store(matrix: ExperimentMatrix) -> BoardStore:
    hf_token = _get_secret_or_env("HF_TOKEN")
    if hf_token:
        return HFHubBoardStore(repo_id=matrix.hf_repo_id, token=hf_token)
    if "fallback_memory_store" not in st.session_state:
        st.session_state.fallback_memory_store = MemoryBoardStore()
    store: MemoryBoardStore = st.session_state.fallback_memory_store
    return store


_SNAPSHOT_TTL_SECONDS = 60.0


def _load_snapshot(
    matrix: ExperimentMatrix,
    store: BoardStore,
    *,
    force_refresh: bool = False,
) -> tuple[dict[str, RunState], BoardConfig, str]:
    now = time.monotonic()
    cached_at = st.session_state.get("board_snapshot_at")
    is_stale = (
        not isinstance(cached_at, (int, float)) or (now - float(cached_at)) >= _SNAPSHOT_TTL_SECONDS
    )
    if force_refresh or "board_snapshot" not in st.session_state or is_stale:
        exp_ids = [exp.exp_id for exp in matrix.experiments]
        head_sha, runs, config = store.load_snapshot(exp_ids)
        st.session_state.board_snapshot = (runs, config, head_sha)
        st.session_state.board_snapshot_at = now
    snapshot: tuple[dict[str, RunState], BoardConfig, str] = st.session_state.board_snapshot
    return snapshot


def _invalidate_snapshot() -> None:
    st.session_state.pop("board_snapshot", None)
    st.session_state.pop("board_snapshot_at", None)


def _format_headline_cell(state: RunState) -> str:
    if not state.manifests:
        return "Pending"
    primary = pick_primary_manifest(state.manifests)
    return f"mAP@50={primary.map50:.4f}, MAE={primary.best_mae:.2f}"


def _format_tier_badge(tier: TierName) -> str:
    return "Mandatory" if tier == "mandatory" else "Optional"


def _format_imgsz_cell(imgsz: int | list[int] | None) -> str:
    if imgsz is None:
        return "—"
    if isinstance(imgsz, list):
        return "×".join(str(dim) for dim in imgsz)
    return str(imgsz)


_HOST_DISPLAY_NAMES: dict[HostName, str] = {
    "kaggle": "Kaggle",
    "colab": "Google Colab",
    "lightning": "Lightning AI",
}


def _render_mission_ticker(summary: MissionAvailabilitySummary) -> None:
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Running", summary.running_count)
    c2.metric("Claimed", summary.claimed_count)
    c3.metric("Mandatory Open", summary.mandatory_open_ready)
    c4.metric("Optional Open", summary.optional_open_ready)
    c5.metric("Done", summary.done_count)
    c6.metric("Failed / Blocked", f"{summary.failed_count} / {summary.blocked_count}")

    st.caption("GPU Host Availability")
    host_cols = st.columns(len(HOST_ORDER))
    for col, host_key in zip(host_cols, HOST_ORDER, strict=True):
        avail = summary.hosts[host_key]
        label = _HOST_DISPLAY_NAMES[host_key]
        status_icon = "🟢" if avail.status_label == "Free / Idle" else "🟡"
        with col, st.container(border=True):
            st.markdown(f"**{label}** — {status_icon} `{avail.status_label}`")
            st.caption(avail.recommendation_text)


def _render_mission_board(
    matrix: ExperimentMatrix,
    runs: dict[str, RunState],
) -> None:
    st.subheader("CP2-2 Experiment Mission Board")
    tier_filter = st.radio(
        "Filter by Tier",
        options=["All", "Mandatory", "Optional"],
        horizontal=True,
        key="board_tier_filter",
    )

    done_count = 0
    running_count = 0
    claimed_count = 0
    open_count = 0
    failed_count = 0
    blocked_count = 0

    rows: list[dict[str, str]] = []
    for spec in matrix.experiments:
        state = runs.get(spec.exp_id, RunState(exp_id=spec.exp_id))
        is_ready, reasons = evaluate_dependencies(spec, runs)
        if state.status == "done":
            done_count += 1
        elif state.status == "running":
            running_count += 1
        elif state.status == "claimed":
            claimed_count += 1
        elif state.status == "failed":
            failed_count += 1
        elif not is_ready:
            blocked_count += 1
        else:
            open_count += 1

        tier_label = _format_tier_badge(spec.tier)
        if tier_filter != "All" and tier_label != tier_filter:
            continue

        display_status: str = state.status
        if state.status == "not_started" and not is_ready:
            display_status = f"blocked ({reasons[0]})"

        rows.append(
            {
                "Exp ID": spec.exp_id,
                "Tier": tier_label,
                "Model": f"{spec.model} ({spec.variant})",
                "Status": display_status,
                "Owner": state.owner or "—",
                "Host": state.host or "—",
                "Headline mAP@50 & MAE": _format_headline_cell(state),
                "Updated UTC": state.updated_at_utc[:19].replace("T", " "),
            }
        )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Done", done_count)
    c2.metric("Running", running_count)
    c3.metric("Claimed", claimed_count)
    c4.metric("Open", open_count)
    c5.metric("Failed", failed_count)
    c6.metric("Blocked", blocked_count)

    st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_claim_wizard(
    matrix: ExperimentMatrix,
    runs: dict[str, RunState],
    store: BoardStore,
    head_sha: str,
    active_sha: str,
    write_unlocked: bool,
) -> None:
    st.subheader("Claim & Run Wizard")
    teammate = st.selectbox("Teammate", options=matrix.teammates, key="wizard_teammate")

    exp_options = [exp.exp_id for exp in matrix.experiments]
    selected_exp_id = st.selectbox(
        "Experiment",
        options=exp_options,
        format_func=lambda eid: (
            f"[{_format_tier_badge(matrix.get_experiment(eid).tier)}] "
            f"{eid} — {matrix.get_experiment(eid).title}"
        ),
        key="wizard_exp_id",
    )
    spec = matrix.get_experiment(selected_exp_id)
    state = runs.get(spec.exp_id, RunState(exp_id=spec.exp_id))
    is_ready, blockers = evaluate_dependencies(spec, runs)

    if blockers:
        for reason in blockers:
            st.warning(reason)
    else:
        st.success(f"Dependencies satisfied for `{spec.exp_id}`.")

    if state.status != "not_started":
        st.info(
            f"Current state: **{state.status}** | Owner: **{state.owner or '—'}** | "
            f"Host: **{state.host or '—'}**"
        )
        if state.error_note:
            st.caption(f"Last note: {state.error_note}")

    host_options: list[HostName] = list(spec.allowed_hosts)
    if st.session_state.get("wizard_host") not in host_options:
        st.session_state["wizard_host"] = spec.recommended_host
    default_host_idx = host_options.index(spec.recommended_host)
    selected_host: HostName = st.selectbox(
        "GPU Host",
        options=host_options,
        index=default_host_idx,
        format_func=lambda h: f"{h} (Recommended)" if h == spec.recommended_host else h,
        key="wizard_host",
    )

    launch_sha = (
        state.pinned_sha or active_sha if state.status in {"claimed", "running"} else active_sha
    )
    guide = build_host_run_guide(matrix, spec, selected_host, launch_sha)
    for warning in guide.warnings:
        st.warning(warning)

    is_owner = state.owner is None or state.owner == teammate
    admin_override = False
    if not is_owner:
        admin_override = st.checkbox(
            "Admin override (release another teammate's run)",
            key="wizard_admin_override",
        )
        if not admin_override:
            st.caption(
                f"Only owner **{state.owner}** can Release or Mark Failed unless Admin override is ticked."
            )
    can_release_or_fail = is_owner or admin_override
    button_help = describe_action_button_help(
        state,
        write_unlocked,
        is_ready,
        blockers,
        selected_host,
        spec,
        can_release_or_fail,
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button(
            "Claim Run",
            disabled=not write_unlocked
            or not is_ready
            or selected_host not in spec.allowed_hosts
            or state.status not in {"not_started", "failed"},
            help=button_help["claim"],
            use_container_width=True,
        ):
            if selected_host not in spec.allowed_hosts:
                allowed = ", ".join(spec.allowed_hosts)
                st.error(
                    f"Host '{selected_host}' is not allowed for `{spec.exp_id}` "
                    f"(allowed: {allowed})."
                )
                st.stop()
            new_state = RunState(
                exp_id=spec.exp_id,
                status="claimed",
                owner=teammate,
                host=selected_host,
                pinned_sha=active_sha,
                error_note=None,
                updated_at_utc=utc_now_iso(),
            )
            try:
                store.save_run(
                    new_state,
                    expected_parent_sha=head_sha,
                    commit_message=f"ops({spec.exp_id}): claimed by {teammate} on {selected_host}",
                )
                _invalidate_snapshot()
                st.success(f"Claimed `{spec.exp_id}` for {teammate}.")
                st.rerun()
            except ConcurrentUpdateError as exc:
                st.error(str(exc))
            except BoardStoreError as exc:
                st.error(f"Commit failed: {exc}")

    with col_b:
        if st.button(
            "Mark Running",
            disabled=not write_unlocked
            or not is_ready
            or state.status not in {"claimed", "failed"},
            help=button_help["running"],
            use_container_width=True,
        ):
            new_state = state.model_copy(
                update={
                    "status": "running",
                    "owner": state.owner or teammate,
                    "host": state.host or selected_host,
                    "pinned_sha": state.pinned_sha or active_sha,
                    "updated_at_utc": utc_now_iso(),
                }
            )
            try:
                store.save_run(
                    new_state,
                    expected_parent_sha=head_sha,
                    commit_message=f"ops({spec.exp_id}): marked running by {teammate}",
                )
                _invalidate_snapshot()
                st.success(f"Marked `{spec.exp_id}` as running.")
                st.rerun()
            except ConcurrentUpdateError as exc:
                st.error(str(exc))
            except BoardStoreError as exc:
                st.error(f"Commit failed: {exc}")

    with col_c:
        if st.button(
            "Release Run",
            disabled=(
                not write_unlocked
                or state.status not in {"claimed", "running"}
                or not can_release_or_fail
            ),
            help=button_help["release"],
            use_container_width=True,
        ):
            new_state = RunState(
                exp_id=spec.exp_id,
                status="not_started",
                updated_at_utc=utc_now_iso(),
            )
            try:
                override_note = " (admin override)" if admin_override and not is_owner else ""
                store.save_run(
                    new_state,
                    expected_parent_sha=head_sha,
                    commit_message=f"ops({spec.exp_id}): released by {teammate}{override_note}",
                )
                _invalidate_snapshot()
                st.success(f"Released `{spec.exp_id}` back to open.")
                st.rerun()
            except ConcurrentUpdateError as exc:
                st.error(str(exc))
            except BoardStoreError as exc:
                st.error(f"Commit failed: {exc}")

    st.info(describe_next_step_callout(state, write_unlocked=write_unlocked, is_ready=is_ready))

    with st.expander("Mark Failed (with Error Note)"):
        error_note = st.text_input("Failure / OOM / Timeout Note", key="wizard_error_note")
        if st.button(
            "Mark Failed",
            disabled=(
                not write_unlocked
                or state.status not in {"claimed", "running", "failed"}
                or not error_note.strip()
                or not can_release_or_fail
            ),
            help=button_help["failed"],
        ):
            new_state = state.model_copy(
                update={
                    "status": "failed",
                    "owner": state.owner or teammate,
                    "host": state.host or selected_host,
                    "error_note": error_note.strip(),
                    "updated_at_utc": utc_now_iso(),
                }
            )
            try:
                override_note = " (admin override)" if admin_override and not is_owner else ""
                store.save_run(
                    new_state,
                    expected_parent_sha=head_sha,
                    commit_message=f"ops({spec.exp_id}): marked failed by {teammate}{override_note}",
                )
                _invalidate_snapshot()
                st.warning(f"Marked `{spec.exp_id}` as failed.")
                st.rerun()
            except ConcurrentUpdateError as exc:
                st.error(str(exc))
            except BoardStoreError as exc:
                st.error(f"Commit failed: {exc}")

    st.divider()
    if (
        state.status in {"claimed", "running"}
        and state.pinned_sha
        and state.pinned_sha != active_sha
    ):
        st.info(
            f"Launch snippet uses claimed commit `{state.pinned_sha[:12]}` "
            f"(board active SHA is `{active_sha[:12]}`)."
        )
    st.markdown(f"**{guide.summary}**")
    for step in guide.steps:
        with st.container(border=True):
            st.markdown(f"**Step {step.step_number}: {step.title}**")
            st.markdown(step.instruction)
            if step.tip:
                st.caption(f"Tip: {step.tip}")
            if step.code:
                st.code(step.code, language=step.code_language)


def _suggest_next_ready_run(
    matrix: ExperimentMatrix,
    runs: dict[str, RunState],
) -> ExperimentSpec | None:
    for spec in matrix.experiments:
        state = runs.get(spec.exp_id, RunState(exp_id=spec.exp_id))
        if state.status != "not_started":
            continue
        is_ready, _ = evaluate_dependencies(spec, runs)
        if is_ready:
            return spec
    return None


def _render_post_submit_summary(
    matrix: ExperimentMatrix,
    runs: dict[str, RunState],
) -> None:
    last_wa = st.session_state.get("last_submitted_whatsapp")
    if last_wa:
        wa_exp_id, wa_text = last_wa
        st.markdown(f"**Copy 3-Line WhatsApp Update (`{wa_exp_id}`):**")
        st.code(wa_text, language="text")

    next_spec = _suggest_next_ready_run(matrix, runs)
    if next_spec is not None:
        st.info(
            f"Suggested next unclaimed ready run: **{next_spec.exp_id}** — "
            f"{next_spec.title} (recommended host: `{next_spec.recommended_host}`)"
        )


def _render_submit_tab(
    matrix: ExperimentMatrix,
    runs: dict[str, RunState],
    store: BoardStore,
    head_sha: str,
    active_sha: str,
    write_unlocked: bool,
) -> None:
    st.subheader("Submit Results & Upload Eval Manifest")
    active_candidates = [
        exp.exp_id
        for exp in matrix.experiments
        if runs.get(exp.exp_id, RunState(exp_id=exp.exp_id)).status in {"claimed", "running"}
    ]
    if not active_candidates:
        st.info("No claimed or running experiments found. Claim an experiment in Tab 2 first.")
        _render_post_submit_summary(matrix, runs)
        return

    selected_exp_id = st.selectbox(
        "Claimed / Running Experiment",
        options=active_candidates,
        format_func=lambda eid: (
            f"{eid} — {runs[eid].owner or 'Unassigned'} ({runs[eid].host or 'host?'})"
        ),
        key="submit_exp_id",
    )
    spec = matrix.get_experiment(selected_exp_id)
    state = runs[selected_exp_id]

    run_url_raw = st.text_input(
        "Run URL (Kaggle / Colab / Lightning https:// link)",
        value=state.run_url or "",
        key="submit_run_url",
    )
    hf_sha_raw = ""
    if spec.requires_hf_push:
        hf_sha_raw = st.text_input(
            "HF Hub Weight Commit SHA (40-char lowercase hex)",
            value=state.hf_commit_sha or "",
            key="submit_hf_sha",
        )
    else:
        st.caption("`d3_smoke` skips HF Hub weight push (`requires_hf_push: false`).")

    uploaded = st.file_uploader(
        f"Upload {spec.expected_manifests} EvalManifest JSON file(s) (max 500 KB each)",
        type=["json"],
        accept_multiple_files=True,
        key="submit_manifest_files",
    )

    uploaded_pairs: list[tuple[str, bytes]] = [
        (item.name, item.getvalue()) for item in (uploaded or [])
    ]
    expected_split_shas = resolve_expected_split_shas(matrix)

    validated_summaries = None
    if uploaded_pairs:
        try:
            validated_summaries = validate_uploaded_manifests(
                spec, uploaded_pairs, expected_split_shas
            )
            st.success(f"Validated {len(validated_summaries)} manifest(s) cleanly.")
            st.dataframe(
                [s.model_dump() for s in validated_summaries],
                use_container_width=True,
                hide_index=True,
            )
        except ManifestValidationError as exc:
            st.error(f"Manifest validation failed: {exc}")

    submit_disabled = not write_unlocked or validated_summaries is None
    if st.button("Commit Results & Manifests to HF Hub", disabled=submit_disabled):
        assert validated_summaries is not None
        try:
            clean_url = validate_https_url(run_url_raw, field_name="Run URL")
            clean_hf_sha = (
                validate_sha40(hf_sha_raw, field_name="HF Hub Weight SHA")
                if spec.requires_hf_push
                else None
            )
        except ValueError as exc:
            st.error(str(exc))
            return

        done_state = state.model_copy(
            update={
                "status": "done",
                "pinned_sha": state.pinned_sha or active_sha,
                "run_url": clean_url,
                "hf_commit_sha": clean_hf_sha,
                "manifests": validated_summaries,
                "error_note": None,
                "updated_at_utc": utc_now_iso(),
            }
        )
        try:
            store.save_run(
                done_state,
                expected_parent_sha=head_sha,
                commit_message=f"ops({spec.exp_id}): submit results by {done_state.owner or 'team'}",
                manifest_files=uploaded_pairs,
            )
            _invalidate_snapshot()
            st.session_state.last_submitted_whatsapp = (
                spec.exp_id,
                format_whatsapp_update(spec, done_state),
            )
            st.success(f"Committed `{spec.exp_id}` results to Private HF Hub.")
            st.rerun()
        except ConcurrentUpdateError as exc:
            st.error(str(exc))
        except BoardStoreError as exc:
            st.error(f"Commit failed: {exc}")

    _render_post_submit_summary(matrix, runs)


def _render_leaderboard(
    matrix: ExperimentMatrix,
    runs: dict[str, RunState],
) -> None:
    st.subheader("CP2 Dense Shelf Detection Leaderboard")
    cp1 = matrix.cp1_baseline
    rows: list[dict[str, object]] = [
        {
            "Exp ID": cp1.exp_id,
            "Tier": "Baseline",
            "Model": cp1.model,
            "Split": "val",
            "Imgsz": "640",
            "Host": cp1.host,
            "mAP@50": round(cp1.map50, 4),
            "mAP@50:95": round(cp1.map50_95, 4),
            "Best Count MAE": round(cp1.best_mae, 2),
            "RMSE": round(cp1.best_rmse, 3),
            "Run URL": cp1.run_url,
            "HF Commit": f"https://huggingface.co/{matrix.hf_repo_id}/commit/{cp1.hf_commit_sha}",
        }
    ]

    for spec in matrix.experiments:
        state = runs.get(spec.exp_id)
        if state is None or state.status != "done" or not state.manifests:
            continue
        hf_link = (
            f"https://huggingface.co/{matrix.hf_repo_id}/commit/{state.hf_commit_sha}"
            if state.hf_commit_sha
            else ""
        )
        for manifest in state.manifests:
            rows.append(
                {
                    "Exp ID": f"{spec.exp_id} ({manifest.mode})",
                    "Tier": _format_tier_badge(spec.tier),
                    "Model": spec.model,
                    "Split": manifest.split,
                    "Imgsz": _format_imgsz_cell(manifest.imgsz),
                    "Host": state.host or "—",
                    "mAP@50": round(manifest.map50, 4),
                    "mAP@50:95": round(manifest.map50_95, 4),
                    "Best Count MAE": round(manifest.best_mae, 2),
                    "RMSE": round(manifest.best_rmse, 3),
                    "Run URL": state.run_url or "",
                    "HF Commit": hf_link,
                }
            )

    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Run URL": st.column_config.LinkColumn("Run URL", display_text="Open Run"),
            "HF Commit": st.column_config.LinkColumn("HF Commit", display_text="HF SHA"),
        },
    )


def main() -> None:
    """Render the Team 29 MLOps Training Control Plane Streamlit UI."""
    st.set_page_config(
        page_title="Team 29 — MLOps Training Control Plane",
        page_icon="🎯",
        layout="wide",
    )
    st.title("Team 29 — MLOps Training Control Plane (Internal Dev Tool)")
    st.info(
        "Standalone experiment-orchestration utility for CP2 GPU training runs — strictly "
        "decoupled from the Stage 0–5 Store-Ops Retail CV & BI system and tools/project_kb/."
    )

    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)
    store = _get_store(matrix)

    with st.sidebar:
        refresh_clicked = st.button("Refresh Board", use_container_width=True)
        runs, board_config, head_sha = _load_snapshot(matrix, store, force_refresh=refresh_clicked)
        active_sha = board_config.active_pinned_sha or matrix.default_pinned_sha

        st.markdown(f"**Active `PINNED_SHA`:** `{active_sha[:12]}`")
        st.caption(f"Full SHA: `{active_sha}`")
        st.markdown(f"**Dataset Slug:** `{matrix.dataset_slug}`")
        st.caption(f"Board Head: `{head_sha[:12]}`")
        if isinstance(store, MemoryBoardStore):
            st.warning("HF_TOKEN missing: running in ephemeral local memory mode.")

        st.divider()
        st.subheader("Team Write Access")
        provided_passcode = st.text_input("Team Passcode", type="password", key="team_passcode")
        expected_passcode = _get_secret_or_env("TEAM_PASSCODE")
        write_unlocked = verify_passcode(provided_passcode, expected_passcode)
        if write_unlocked:
            st.success("Write access unlocked.")
        else:
            st.caption("Read-only mode. Enter TEAM_PASSCODE to claim or submit runs.")

        if write_unlocked:
            with st.expander("Admin: Override Active PINNED_SHA"):
                override_sha = st.text_input(
                    "New 40-char Git SHA", value=active_sha, key="admin_pinned_sha"
                )
                admin_owner = st.selectbox(
                    "Updated By", options=matrix.teammates, key="admin_updated_by"
                )
                if st.button("Apply PINNED_SHA Override"):
                    try:
                        validated = validate_sha40(override_sha, field_name="active_pinned_sha")
                        new_cfg = BoardConfig(
                            active_pinned_sha=validated,
                            updated_by=admin_owner,
                            updated_at_utc=utc_now_iso(),
                        )
                        store.save_config(
                            new_cfg,
                            expected_parent_sha=head_sha,
                            commit_message=f"ops(config): update active PINNED_SHA by {admin_owner}",
                        )
                        _invalidate_snapshot()
                        st.success(f"Updated active PINNED_SHA -> {validated[:12]}")
                        st.rerun()
                    except (ValueError, BoardStoreError) as exc:
                        st.error(str(exc))

    mission_summary = summarize_mission_and_hosts(matrix, runs)
    _render_mission_ticker(mission_summary)

    tab_board, tab_claim, tab_submit, tab_leaderboard = st.tabs(
        [
            "Mission Board",
            "Claim & Run Wizard",
            "Submit Results & Upload Manifest",
            "CP2 Leaderboard",
        ]
    )

    with tab_board:
        _render_mission_board(matrix, runs)
    with tab_claim:
        _render_claim_wizard(matrix, runs, store, head_sha, active_sha, write_unlocked)
    with tab_submit:
        _render_submit_tab(matrix, runs, store, head_sha, active_sha, write_unlocked)
    with tab_leaderboard:
        _render_leaderboard(matrix, runs)


if __name__ == "__main__":
    main()
