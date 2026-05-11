import asyncio
import html

import streamlit as st

from scenario_agent.client import APP_TITLE, DirectChatClient, SCENARIO_LABEL


def _async_run(coro):
    return asyncio.run(coro)


def _render_message_block(sender: str, text: str, target=None):
    target = target or st
    escaped = html.escape(text).replace("\n", "<br>")
    if sender == "user":
        target.markdown(
            f"""
            <div style="background-color: #e0e0e0; border-radius: 10px; padding: 10px; margin-bottom: 10px; text-align: right;">
                <span style="font-weight: bold;">You:</span> {escaped}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        target.markdown(
            f"""
            <div style="background-color: #f0f8ff; border-radius: 10px; padding: 10px; margin-bottom: 10px;">
                <span style="font-weight: bold; color:#000000;">{APP_TITLE}:</span> <span style="color:#000000;">{escaped}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


async def _stream_agent_turn(client, agent, query: str, message_history: list, placeholder):
    accumulated = ""
    async for event in client.stream_agent_with_error_handling(
        agent,
        query,
        message_history=message_history,
        suppress_logs=True,
    ):
        event_type = event.get("type")
        if event_type == "delta":
            accumulated += event.get("text", "")
            _render_message_block("agent", accumulated, placeholder)
            continue

        if event_type == "complete":
            output = event.get("output", accumulated)
            _render_message_block("agent", output, placeholder)
            return event

        if event_type == "error":
            error_text = event.get("output", "Streaming failed")
            display_text = (
                f"{accumulated}\n\n[stream interrupted: {error_text}]"
                if accumulated
                else error_text
            )
            _render_message_block("agent", display_text, placeholder)
            return {
                **event,
                "output": display_text,
            }

    display_text = accumulated or "Streaming finished without a final response."
    _render_message_block("agent", display_text, placeholder)
    return {
        "output": display_text,
        "messages": message_history,
        "model_name": client.display_model_name,
    }


def _on_send():
    user_text = st.session_state.user_input.strip()
    if not user_text:
        return

    st.session_state.chat_history.append({"sender": "user", "text": user_text})
    st.session_state.new_message_to_process = user_text

    # clear input after sending
    st.session_state.user_input = ""


def start_session():
    if st.session_state.get("connected"):
        return

    client = DirectChatClient()
    agent = _async_run(client.setup_agent_with_system_prompt())

    st.session_state.client = client
    st.session_state.agent = agent
    st.session_state.connected = True

    # store session ids and empty chat
    st.session_state.session_ids = client.get_all_session_ids()
    st.session_state.model_name = client.display_model_name
    st.session_state.chat_history = []
    st.session_state.message_history = []
    st.session_state.system_prompt_template = client.system_prompt_template
    st.session_state.pending_greeting = True


def process_startup_greeting():
    if not st.session_state.get("connected"):
        return

    client: DirectChatClient = st.session_state.client
    agent = st.session_state.agent

    _async_run(client.prefill_session_prefix())

    greeting_template = client.build_opening_prompt()
    placeholder = st.empty()
    result = _async_run(
        _stream_agent_turn(
            client,
            agent,
            greeting_template,
            [],
            placeholder,
        )
    )
    output = result.get("output") if isinstance(result, dict) else str(result)
    st.session_state.chat_history.append({"sender": "agent", "text": output})
    st.session_state.message_history = result.get("messages", [])


def process_new_message(user_text: str):
    if not st.session_state.get("connected"):
        st.warning("Start a session first")
        return

    client: DirectChatClient = st.session_state.client
    agent = st.session_state.agent

    placeholder = st.empty()
    result = _async_run(
        _stream_agent_turn(
            client,
            agent,
            user_text,
            st.session_state.get("message_history", []),
            placeholder,
        )
    )

    output = result.get("output") if isinstance(result, dict) else str(result)
    st.session_state.chat_history.append({"sender": "agent", "text": output})
    st.session_state.message_history = result.get(
        "messages", st.session_state.get("message_history", [])
    )


def end_session():
    client = st.session_state.get("client")
    if client:
        _async_run(client.close())

    for k in [
        "client",
        "agent",
        "connected",
        "session_ids",
        "model_name",
        "chat_history",
        "message_history",
        "pending_greeting",
    ]:
        if k in st.session_state:
            del st.session_state[k]


def render_chat():
    for entry in st.session_state.get("chat_history", []):
        _render_message_block(entry["sender"], entry["text"])


def main():
    st.title(APP_TITLE)
    st.caption(f"Default scenario: {SCENARIO_LABEL}")

    st.markdown(
        """
        <style>
        div[data-testid="stHorizontalBlock"] {
            display: flex;
            align-items: flex-end;
            gap: 0.5rem;
        }
        .stTextInput > div > div > input {
            min-height: 3em;
            vertical-align: middle;
            padding-top: 0.75rem;
            padding-bottom: 0.75rem;
        }
        button[data-testid="stButton-send_message_button"] {
            height: 3em;
            width: 3em;
            border-radius: 50%;
            margin: 0px;
            padding: 0px;
            display: flex;
            justify-content: center;
            align-items: center;
            font-size: 1.2em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Session")
        if not st.session_state.get("connected"):
            if st.button("Start Session"):
                with st.spinner("Connecting to the local model..."):
                    start_session()
        else:
            st.success("Connected")
            if st.button("End Session"):
                end_session()

        model_name = st.session_state.get("model_name")
        if model_name:
            st.write(f"**Model:** {model_name}")
        system_prompt_template = st.session_state.get("system_prompt_template")
        if system_prompt_template:
            st.write(f"**Prompt Template:** {system_prompt_template}")

        session_ids = st.session_state.get("session_ids")
        if session_ids:
            st.write("**Active Session:**")
            for name, sid in session_ids.items():
                st.write(f"- {name}: {sid}")

    # Main chat area
    if not st.session_state.get("connected"):
        st.info(
            "Start a session from the sidebar to begin chatting with the local scenario agent."
        )
        return

    render_chat()

    if st.session_state.pop("pending_greeting", False):
        with st.spinner("Starting the scenario..."):
            process_startup_greeting()
            st.rerun()

    if user_text_to_process := st.session_state.pop("new_message_to_process", None):
        with st.spinner("Thinking..."):
            process_new_message(user_text_to_process)
            st.rerun()

    col_text, col_send = st.columns([0.9, 0.1])

    with col_text:
        st.text_input("Your message", key="user_input", label_visibility="collapsed")

    with col_send:
        st.button("➡️", on_click=_on_send, key="send_message_button")


if __name__ == "__main__":
    main()
