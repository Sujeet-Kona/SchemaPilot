"""Streamlit interface for SchemaPilot.

Run locally with:
    MODEL_PATH=/path/to/model.gguf streamlit run app/streamlit_app.py

The model may also be loaded from MODEL_REPO + MODEL_FILE.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from samples.download_chinook import ensure_chinook  # noqa: E402

from text2sql.serve.db_loader import (  # noqa: E402
    MAX_CSV_FILES,
    MAX_UPLOAD_BYTES,
    SessionStore,
    UploadError,
)
from text2sql.serve.service import (  # noqa: E402
    MAX_QUESTION_CHARS,
    QueryError,
    load_default_service,
)


st.set_page_config(
    page_title="SchemaPilot",
    page_icon="🧭",
    layout="wide",
)

SAMPLE_NAME = "Chinook sample database"
EXAMPLES = [
    "How many tracks are there in each genre?",
    "Which 5 customers spent the most in total?",
    "List the albums by AC/DC.",
    "What is the average track length in minutes per media type?",
]


@st.cache_resource(show_spinner="Loading the model and sample database...")
def get_resources():
    """Share the model, upload store and sample database across Streamlit sessions."""
    service = load_default_service()
    store = SessionStore()
    sample_db = ensure_chinook()
    return service, store, Path(sample_db)


def _active_database(store: SessionStore, sample_db: Path) -> Path:
    """Return the current session database, falling back to the bundled sample."""
    session_id = st.session_state.get("schema_pilot_session_id")
    if not session_id:
        return sample_db
    session = store.get(session_id)
    if session is None:
        st.session_state.pop("schema_pilot_session_id", None)
        st.warning("Your uploaded database expired. The sample database is active again.")
        return sample_db
    return session.db_path


def _replace_uploads(uploaded_files, store: SessionStore) -> None:
    """Validate and stage uploads before creating a per-session SQLite database."""
    if not uploaded_files:
        st.info("Choose a SQLite database or one or more CSV files first.")
        return
    if len(uploaded_files) > MAX_CSV_FILES:
        st.error(f"You can upload at most {MAX_CSV_FILES} files.")
        return

    total_bytes = sum(file.size for file in uploaded_files)
    if total_bytes > MAX_UPLOAD_BYTES:
        st.error(f"The combined upload limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        return

    staged_files = []
    try:
        with tempfile.TemporaryDirectory(prefix="schemapilot_upload_") as temp_dir:
            temp_root = Path(temp_dir)
            for index, uploaded in enumerate(uploaded_files):
                suffix = Path(uploaded.name).suffix.lower()
                staged_path = temp_root / f"upload_{index}{suffix}"
                staged_path.write_bytes(uploaded.getvalue())
                staged_files.append((uploaded.name, staged_path))

            new_session = store.create(staged_files)

        old_session_id = st.session_state.get("schema_pilot_session_id")
        if old_session_id:
            store.delete(old_session_id)
        st.session_state["schema_pilot_session_id"] = new_session.session_id
        st.session_state.pop("schema_pilot_last_answer", None)
        st.success("Upload ready. Ask a question about its schema.")
    except (UploadError, OSError, ValueError) as exc:
        st.error(f"Upload rejected: {exc}")


def main() -> None:
    """Render the SchemaPilot application."""
    st.title("🧭 SchemaPilot")
    st.caption("Ask questions about your data. SchemaPilot generates SQL and executes it safely.")
    st.warning(
        "Generated SQL can be incorrect. Review the SQL before relying on the results. "
        "Only read-only SELECT queries are permitted."
    )

    try:
        service, store, sample_db = get_resources()
    except Exception as exc:
        st.error(
            "SchemaPilot could not start its model. Configure MODEL_PATH, or both "
            "MODEL_REPO and MODEL_FILE, and check that the model file is accessible."
        )
        st.exception(exc)
        st.stop()

    with st.sidebar:
        st.header("Your data")
        st.write(f"Currently using **{SAMPLE_NAME}** unless you upload your own database.")
        uploaded_files = st.file_uploader(
            "Upload a SQLite database or CSV files",
            type=["sqlite", "sqlite3", "db", "csv"],
            accept_multiple_files=True,
            help="Upload one SQLite file, or up to 20 CSV files. Combined size limit: 50 MB.",
        )
        if st.button("Use uploaded data", type="primary", use_container_width=True):
            _replace_uploads(uploaded_files, store)
        if st.button("Switch to sample database", use_container_width=True):
            old_session_id = st.session_state.pop("schema_pilot_session_id", None)
            if old_session_id:
                store.delete(old_session_id)
            st.session_state.pop("schema_pilot_last_answer", None)
            st.success(f"Switched to {SAMPLE_NAME}.")

    database_path = _active_database(store, sample_db)
    with st.expander("View database schema", expanded=False):
        try:
            st.code(service.schema_preview(database_path), language="sql")
        except Exception as exc:
            st.error(f"Could not read the database schema: {exc}")

    st.subheader("Ask your data")
    with st.form("schema_pilot_query_form"):
        question = st.text_input(
            "Question in plain English",
            placeholder=EXAMPLES[0],
            max_chars=MAX_QUESTION_CHARS,
        )
        st.caption("Examples: " + " · ".join(EXAMPLES))
        submitted = st.form_submit_button("Generate SQL and run", type="primary")

    if submitted:
        if not question.strip():
            st.error("Enter a question first.")
        else:
            with st.spinner("Generating SQL and safely querying your database..."):
                try:
                    answer = service.answer(database_path, question)
                    st.session_state["schema_pilot_last_answer"] = answer.to_dict()
                except QueryError as exc:
                    st.session_state.pop("schema_pilot_last_answer", None)
                    if exc.sql:
                        st.code(exc.sql, language="sql")
                    st.error(f"{exc.kind.title()}: {exc}")
                except Exception as exc:
                    st.session_state.pop("schema_pilot_last_answer", None)
                    st.error(f"Query failed: {exc}")

    answer = st.session_state.get("schema_pilot_last_answer")
    if answer:
        st.subheader("Generated SQL")
        st.code(answer["sql"], language="sql")
        st.caption(
            f"{len(answer['rows'])} row(s) returned in {answer['latency_ms'] / 1000:.2f} s"
            + (" · one self-correction was used" if answer["corrected"] else "")
        )
        st.subheader("Query results")
        st.dataframe(
            pd.DataFrame(answer["rows"], columns=answer["columns"]),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
