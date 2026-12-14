"""Local-only FastAPI server wrapping bci_study context ranking and MI error simulation."""

from __future__ import annotations

import html
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from demo.backend.config import (
    ALLOWED_CORS_ORIGINS,
    BANNER_TEXT,
    COMPARISON_LABEL,
    CSV_SESSION_LABEL,
    DEFAULT_PORT,
    DEMO_DIR,
    HOST,
    WORKING_TITLE,
    check_runtime_assets,
)
from demo.backend.discretizer import DISCRETIZATION_SPEC
from demo.backend.session import DemoSession, DemoStateError


class RankRequest(BaseModel):
    cue_overrides: dict[str, str] | None = None


class PressRequest(BaseModel):
    action: str = Field(..., description="left_fist|right_fist|both_fists|both_feet or up|down|cancel_undo|select")


class ResetRequest(BaseModel):
    mode: str = "free_play"
    strategy: str = "learned_multi_cue"
    scenario: str = "stationary_heterogeneous"
    household_id: int = 0
    household_seed: int = 5042
    seed: int = 42
    n_episodes: int | None = None
    accuracy: float = 0.4035
    subject_id: int | None = None
    target_command: str | None = None
    room: str = "bedroom"
    hour_of_day: float = 22.5
    temp_c: float = 23.0
    light_pct: float = 70.0
    device_states: str = "lights_active"
    activity: str | None = None
    last_command: str = "lighting"


class SetContextRequest(BaseModel):
    room: str | None = None
    hour_of_day: float | None = None
    temp_c: float | None = None
    light_pct: float | None = None
    device_states: str | None = None
    activity: str | None = None
    last_command: str | None = None
    target_command: str | None = None
    selected_device: str | None = None
    accuracy: float | None = None
    device_visuals_patch: dict[str, Any] | None = None


class NextEpisodeRequest(BaseModel):
    target_command: str | None = None


class ComparisonRequest(BaseModel):
    scenario: str | None = None
    household_id: int | None = None
    household_seed: int | None = None
    seed: int | None = None
    n_episodes: int | None = None


def create_app(asset_root: Any = None) -> FastAPI:
    """Create FastAPI instance with restricted localhost CORS and single local DemoSession."""
    session = DemoSession()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield

    application = FastAPI(title=WORKING_TITLE, lifespan=lifespan)
    application.state.demo_session = session

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_CORS_ORIGINS),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @application.get("/")
    def root_page() -> Any:
        dist_index = DEMO_DIR / "frontend" / "dist" / "index.html"
        if dist_index.is_file():
            return FileResponse(dist_index)
        safe_title = html.escape(WORKING_TITLE)
        safe_banner = html.escape(BANNER_TEXT)
        return HTMLResponse(
            "<!doctype html><html lang='en'><head><meta charset='utf-8'/>"
            f"<title>{safe_title}</title></head><body>"
            f"<div id='simulation-banner' role='alert' style='padding:10px;background:#7c2d12;color:#fff;font-weight:700;'>"
            f"{safe_banner}</div>"
            f"<h1>{safe_title}</h1>"
            "<p>FastAPI local backend active. Build demo/frontend to enable the 3D view.</p>"
            "<p>API docs: <a href='/docs'>/docs</a> | State: <a href='/api/state'>/api/state</a></p>"
            "</body></html>"
        )

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        asset_status = check_runtime_assets(asset_root=asset_root)
        return {
            "status": "ok",
            "working_title": WORKING_TITLE,
            "banner": BANNER_TEXT,
            "comparison_label": COMPARISON_LABEL,
            "csv_session_label": CSV_SESSION_LABEL,
            "assets_ready": asset_status["ready"],
            "host_binding": HOST,
            "allowed_cors_origins": list(ALLOWED_CORS_ORIGINS),
            "frozen_config": {
                "selected_alpha": session.frozen.selected_alpha,
                "selected_learning_rate": session.frozen.selected_learning_rate,
                "budget": session.frozen.budget,
                "menu_size": session.frozen.menu_size,
            },
            "discretization_spec": DISCRETIZATION_SPEC,
        }

    @application.get("/api/assets_status")
    def assets_status() -> dict[str, Any]:
        return check_runtime_assets(asset_root=asset_root)

    @application.get("/api/state")
    def get_state() -> dict[str, Any]:
        return session.get_state()

    @application.post("/api/rank")
    def rank_endpoint(req: RankRequest | None = None) -> dict[str, Any]:
        overrides = req.cue_overrides if req is not None else None
        try:
            return session.rank_preview(cue_overrides=overrides)
        except (DemoStateError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/press")
    def press_endpoint(req: PressRequest) -> dict[str, Any]:
        try:
            return session.press(req.action)
        except (DemoStateError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/undo")
    def undo_endpoint() -> dict[str, Any]:
        """Trigger a simulated both_fists (cancel/undo) MI press."""
        try:
            return session.press("both_fists")
        except (DemoStateError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/reset")
    def reset_endpoint(req: ResetRequest) -> dict[str, Any]:
        try:
            return session.reset(
                mode=req.mode,
                strategy=req.strategy,
                scenario=req.scenario,
                household_id=req.household_id,
                household_seed=req.household_seed,
                seed=req.seed,
                n_episodes=req.n_episodes,
                accuracy=req.accuracy,
                subject_id=req.subject_id,
                target_command=req.target_command,
                room=req.room,
                hour_of_day=req.hour_of_day,
                temp_c=req.temp_c,
                light_pct=req.light_pct,
                device_states=req.device_states,
                activity=req.activity,
                last_command=req.last_command,
            )
        except (DemoStateError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/set_context")
    def set_context_endpoint(req: SetContextRequest) -> dict[str, Any]:
        try:
            return session.set_context(
                room=req.room,
                hour_of_day=req.hour_of_day,
                temp_c=req.temp_c,
                light_pct=req.light_pct,
                device_states=req.device_states,
                activity=req.activity,
                last_command=req.last_command,
                target_command=req.target_command,
                selected_device=req.selected_device,
                accuracy=req.accuracy,
                device_visuals_patch=req.device_visuals_patch,
            )
        except (DemoStateError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/next_episode")
    def next_episode_endpoint(req: NextEpisodeRequest | None = None) -> dict[str, Any]:
        target_cmd = req.target_command if req is not None else None
        try:
            return session.next_episode(target_command=target_cmd)
        except (DemoStateError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/run_comparison")
    def run_comparison_endpoint(req: ComparisonRequest | None = None) -> dict[str, Any]:
        r = req if req is not None else ComparisonRequest()
        try:
            return session.run_comparison(
                scenario=r.scenario,
                household_id=r.household_id,
                household_seed=r.household_seed,
                seed=r.seed,
                n_episodes=r.n_episodes,
            )
        except (DemoStateError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/api/get_log")
    def get_log_endpoint() -> dict[str, Any]:
        return {
            "banner": BANNER_TEXT,
            "count": len(session.session_log),
            "entries": list(session.session_log),
        }

    @application.get("/api/export_csv")
    def export_csv_endpoint() -> PlainTextResponse:
        csv_text = session.export_log_csv()
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=demo_session_log.csv",
                "X-Demo-Label": CSV_SESSION_LABEL,
            },
        )

    dist_dir = DEMO_DIR / "frontend" / "dist"
    if dist_dir.is_dir():
        for sub in ("assets", "draco"):
            sub_dir = dist_dir / sub
            if sub_dir.is_dir():
                application.mount(f"/{sub}", StaticFiles(directory=str(sub_dir)), name=f"frontend_{sub}")

    return application


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=HOST, port=DEFAULT_PORT, log_level="info")


if __name__ == "__main__":
    main()
