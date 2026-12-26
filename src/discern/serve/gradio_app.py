"""The plain Gradio page and the API registration. The only module that imports gradio; it is not
imported by the tests.

The page is a fallback for the React frontend and calls the same `DiscernApi` (contract in
frontend/API.md), which is registered here under explicit api names. Launch it with
`launch_kwargs(engine)`: `allowed_paths` is the session directory, the only place the returned
`*_url` files live, and `strict_cors=False` (opt in with `DISCERN_ALLOW_ANY_ORIGIN=1`) lets a
frontend on another origin call the app from the browser; by default Gradio accepts only same-origin
and localhost origins. On a Hugging Face Space the app listens on 7860 and the Space URL is the
Gradio root the client connects to; ZeroGPU quota is the calling visitor's when the browser sends
their HF token.
"""

import logging
import os
import threading
import time
from collections.abc import Iterator
from typing import Any

import gradio as gr

from discern.serve.api import DiscernApi, summary_markdown
from discern.serve.engine import Engine, build_engine
from discern.serve.gpu import on_space
from discern.serve.session import ALLOWED_EXTENSIONS

logger = logging.getLogger(__name__)

ANY_ORIGIN_ENV_VAR = "DISCERN_ALLOW_ANY_ORIGIN"
SITE_ENV_VAR = "DISCERN_SITE_URL"  # the React frontend, when it is deployed


def build_app(engine: Engine) -> gr.Blocks:
    api = DiscernApi(engine)

    def on_analyse(path: str | None) -> Iterator[tuple[str | None, str, str]]:
        """(session id, status line, summary)"""
        uploaded = api.upload(path)
        if not uploaded["ok"]:
            yield None, uploaded["error"], ""
            return
        session_id = uploaded["session_id"]
        for update in api.analyse(session_id):
            if not update["ok"]:
                yield session_id, update["error"], ""
            elif update["stage"] == "progress":
                yield session_id, f"{update['progress']:.0%}, {update['message']}", ""
            else:
                yield session_id, "Analysis finished.", summary_markdown(update)

    def on_ask(session_id: str | None, question: str) -> str:
        response = api.ask(session_id or "", question)
        return str(response["answer"] if response["ok"] else response["error"])

    serve = engine.settings.thresholds.serve
    # Gradio copies uploads into its own cache; expire them with the session.
    expiry = (int(serve.cleanup_interval_seconds), int(serve.ttl_seconds))
    with gr.Blocks(title="Discern", delete_cache=expiry) as demo:
        gr.Markdown(
            "# Discern\nFinds the moments worth a look in road video: possible collisions, near "
            "misses, riders without helmets and more. It can be wrong, so check what it flags."
        )
        if site := os.environ.get(SITE_ENV_VAR):
            gr.Markdown(f"This is the plain version. The full site, with video, is at {site}")
        if on_space():
            gr.LoginButton()
            demo.load(_whoami, None, gr.Markdown(), api_visibility="private")
        session = gr.State(None)
        upload = gr.File(
            label="Road video or photo",
            file_types=[f".{e}" for e in sorted(ALLOWED_EXTENSIONS)],
            type="filepath",
        )
        analyse = gr.Button("Analyse", variant="primary")
        status, summary = gr.Markdown(), gr.Markdown()
        question = gr.Textbox(
            label="Ask about this upload", placeholder="What should I look at first?"
        )
        answer = gr.Markdown()
        gr.Markdown(engine.notes_markdown())
        analyse.click(on_analyse, upload, [session, status, summary], api_visibility="private")
        question.submit(on_ask, [session, question], answer, api_visibility="private")
        _register_api(api)
    return demo


def _register_api(api: DiscernApi) -> None:
    """API-only endpoints for the React frontend. The upload takes a file, so it goes through a
    hidden File component (which makes the client upload the file first); the rest are typed
    functions that need no components."""
    upload_file = gr.File(type="filepath", visible=False)
    upload_result = gr.JSON(visible=False)
    gr.Button(visible=False).click(
        api.upload, upload_file, upload_result, api_name="discern_upload"
    )
    gr.api(api.info, api_name="discern_info")
    gr.api(api.analyse, api_name="discern_analyse")
    gr.api(api.ask, api_name="discern_ask")
    gr.api(api.feedback, api_name="discern_feedback")
    gr.api(api.cleanup, api_name="discern_cleanup")


def launch_kwargs(engine: Engine) -> dict[str, Any]:
    """`launch(...)` options for the API: serve files from the session directory only, and accept
    browser calls from any origin when `DISCERN_ALLOW_ANY_ORIGIN` is set to 1."""
    return {
        "allowed_paths": [str(engine.store.root.resolve())],
        "strict_cors": os.environ.get(ANY_ORIGIN_ENV_VAR) != "1",
    }


def _whoami(profile: gr.OAuthProfile | None) -> str:
    if profile is None:
        return "Not signed in. Sign in so GPU time is counted against your own quota."
    return f"Signed in as {profile.username}."


def _sweep(engine: Engine) -> None:
    """Delete expired sessions for as long as the app runs, whether or not anyone has it open."""
    while True:
        time.sleep(engine.settings.thresholds.serve.cleanup_interval_seconds)
        try:
            engine.cleanup()
        except Exception:
            logger.exception("deleting expired sessions failed; trying again at the next interval")


def main() -> None:
    """Launch the app for the profile named by DISCERN_PROFILE (default local_lite)."""
    engine = build_engine()
    threading.Thread(target=_sweep, args=(engine,), daemon=True).start()
    if on_space():
        engine.warm_up()
    build_app(engine).queue().launch(**launch_kwargs(engine))


if __name__ == "__main__":
    main()
