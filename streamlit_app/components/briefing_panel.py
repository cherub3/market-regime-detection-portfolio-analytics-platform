"""
Briefing panel component.

Renders a plain-text briefing (e.g. NB07 executive/PM/analyst briefings)
inside a styled container, with section-header detection and a download
button for the raw text.
"""

import re

import streamlit as st


def _format_briefing_markdown(text: str) -> str:
    """
    Lightly format a plain-text briefing for markdown rendering.

    All-caps lines (e.g. "CURRENT STATE", "KEY RISKS") become markdown
    subheaders (####). All other lines are passed through unchanged.
    """
    lines = text.splitlines()
    formatted = []
    for line in lines:
        stripped = line.strip()
        is_header = (
            len(stripped) > 0
            and stripped == stripped.upper()
            and re.search(r"[A-Z]", stripped)
            and len(stripped) <= 60
            and not stripped.startswith(("-", "*", "1.", "2.", "3."))
        )
        if is_header:
            formatted.append(f"#### {stripped}")
        else:
            formatted.append(line)
    return "\n".join(formatted)


def render_briefing(title: str, text: str, download_filename: str = None) -> None:
    """
    Render a briefing panel.

    Parameters
    ----------
    title             : panel title
    text              : raw briefing text
    download_filename : if provided, shows a download button for the raw text
    """
    with st.container(border=True):
        st.subheader(title)

        if not text or not text.strip():
            st.info("No briefing content available.")
            return

        st.markdown(_format_briefing_markdown(text))

        if download_filename:
            st.download_button(
                label="Download briefing (.txt)",
                data=text,
                file_name=download_filename,
                mime="text/plain",
            )
