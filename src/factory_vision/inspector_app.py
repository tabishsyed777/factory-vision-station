"""Streamlit inspector screen for uncertain frames."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from factory_vision.inspector import InspectorStore

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def _image_rgb(path: Path):
    if cv2 is None or not path.exists():
        return None
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main() -> None:
    st.set_page_config(page_title="Factory Vision Inspector", page_icon="🔎", layout="wide")
    data_dir = Path(os.environ.get("FVS_DATA_DIR", "data"))
    store = InspectorStore(data_dir)
    stats = store.stats()
    pending = store.pending()

    st.title("Factory Vision Inspector")
    st.caption(
        "Uncertain frames from the station. Your decision is appended to "
        f"`{store.decisions_path}` for later retraining; test items stay protected."
    )

    cols = st.columns(5)
    cols[0].metric("Pending", stats["pending"])
    cols[1].metric("Decided", stats["decided"])
    cols[2].metric("Good", stats["good"])
    cols[3].metric("Defective", stats["defective"])
    cols[4].metric("Unusable", stats["unusable"])

    with st.sidebar:
        st.header("Station")
        st.write(f"Data directory: `{data_dir}`")
        st.write(f"Queued: **{stats['queued']}**")
        st.write(f"Pending: **{stats['pending']}**")
        st.divider()
        st.markdown(
            "**Decision guide**\n\n"
            "- **Good** - no visible defect\n"
            "- **Defective** - visible defect\n"
            "- **Unusable** - blur, occlusion or bad lighting; excluded from retraining"
        )

    if not pending:
        st.success("No uncertain frames waiting. The station queue is clear.")
    else:
        event = pending[0]
        left, right = st.columns([3, 2])
        with left:
            path = event.resolve(data_dir)
            rgb = _image_rgb(path)
            if rgb is None:
                st.error(f"Frame not found or unreadable: {path}")
            else:
                st.image(rgb, caption=path.name, use_container_width=True)
        with right:
            st.subheader("Frame details")
            st.write(f"Item: `{event.item_id}`")
            st.write(f"Lighting: `{event.lighting}`")
            st.write(f"Defect score: **{event.score:.3f}**")
            st.write(
                f"Uncertain band: `{event.pass_threshold:.2f}` - "
                f"`{event.reject_threshold:.2f}`"
            )
            st.write(f"Captured: `{event.created_at}`")
            note = st.text_area("Note (optional)", key=f"note-{event.event_id}")
            inspector = st.text_input("Inspector", key=f"who-{event.event_id}")
            b1, b2, b3 = st.columns(3)
            clicked = None
            if b1.button("Good", type="primary", use_container_width=True):
                clicked = "good"
            if b2.button("Defective", use_container_width=True):
                clicked = "defective"
            if b3.button("Unusable", use_container_width=True):
                clicked = "unusable"
            if clicked:
                try:
                    store.record_decision(
                        event.event_id,
                        clicked,
                        note=note,
                        inspector=inspector,
                    )
                except (KeyError, ValueError) as exc:
                    st.warning(str(exc))
                else:
                    st.rerun()

    st.divider()
    with st.expander("Decision log", expanded=False):
        decisions = store.decisions()
        if not decisions:
            st.write("No decisions yet.")
        else:
            rows = [
                {
                    "event_id": item.event_id,
                    "label": item.label,
                    "inspector": item.inspector,
                    "decided_at": item.decided_at,
                    "note": item.note,
                }
                for item in reversed(list(decisions.values()))
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)


main()
