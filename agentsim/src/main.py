import asyncio

from colorama import Fore

from scenario_agent.client import APP_TITLE, DirectChatClient


async def main():
    async with DirectChatClient() as client:
        agent = await client.setup_agent_with_system_prompt()
        greeting_template = client.build_opening_prompt()

        print(f"\n{Fore.CYAN}Generating personalized greeting...{Fore.RESET}")
        greeting_result = await client.run_agent_with_error_handling(
            agent,
            greeting_template,
            message_history=[],
            suppress_logs=True,
        )

        print(f"\n{Fore.CYAN}{'=' * 60}")
        print(f"{Fore.CYAN}Chat Session Started")
        print(f"{Fore.CYAN}{'=' * 60}")
        print(f"{Fore.YELLOW}Model: {Fore.WHITE}{client.display_model_name}")
        print(f"{Fore.YELLOW}Session ID: {Fore.WHITE}{client.session_id}")
        print(
            f"{Fore.YELLOW}Prompt Template: "
            f"{Fore.WHITE}{client.system_prompt_template}"
        )
        print(f"{Fore.CYAN}{'=' * 60}")
        print(f"{Fore.YELLOW}Type 'exit' to quit\n")
        print(
            f"{Fore.GREEN}{APP_TITLE}: "
            f"{Fore.LIGHTGREEN_EX}{greeting_result['output']}\n"
        )

        await client.run_chat_in_loop(
            agent,
            session_label=client.session_id,
            suppress_logs=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
