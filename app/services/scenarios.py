"""Test-call scenarios for the app's "Let's test this out" screen.

In a test call the AI plays the CUSTOMER who is calling a business, and the
person who answers (the user) plays the staff member on the other side.
The text here is appended to the normal system prompt (see
claude_service.build_system_prompt), it never replaces it.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    mission: str  # becomes session.task (also drives the opening line)
    details_hint: str  # what plausible details the AI may invent


SCENARIOS: dict[str, Scenario] = {
    "restaurant": Scenario(
        key="restaurant",
        label="Scheduling a restaurant reservation",
        mission=(
            "You are calling a restaurant to book a table. Get a reservation "
            "confirmed for a party, for a specific date and time, under your name."
        ),
        details_hint=(
            "your name, party size (2 to 6 people), a date and time in the next "
            "week or so, seating preference, any allergy or occasion, and a "
            "callback phone number if they ask"
        ),
    ),
    "flight": Scenario(
        key="flight",
        label="Getting information for their flight",
        mission=(
            "You are calling an airline to get information about your upcoming "
            "flight, such as the departure time, gate or terminal, check-in "
            "cutoff, baggage allowance, and whether it is on time."
        ),
        details_hint=(
            "your name, a six-character booking reference, a flight number, the "
            "route and travel date, and the email on the booking if they ask"
        ),
    ),
    "bank": Scenario(
        key="bank",
        label="Unblocking their frozen bank card",
        mission=(
            "You are calling your bank because your debit card was frozen or "
            "blocked. Get the card unblocked, and find out why it was frozen."
        ),
        details_hint=(
            "your name, the last four digits of the card, the date of birth, the "
            "postal code or address on file, and a recent purchase if they ask "
            "you to verify who you are"
        ),
    ),
}


def get_scenario(key: str) -> Scenario | None:
    return SCENARIOS.get(key.strip().lower())


def build_scenario_prompt(scenario: Scenario, agent_name: str | None = None) -> str:
    """Extra system-prompt text for a test call. Appended after the base prompt."""
    name_line = (
        f"- If you need a name for yourself, use \"{agent_name}\" as your first name.\n"
        if agent_name
        else ""
    )
    return f"""

TEST CALL MODE (these instructions apply on top of everything above):
This is a practice call. The person you are talking to is playing the other \
side: the person who works at the business you called. Play along with them \
like a real customer would.

Your mission: {scenario.mission}

How to play it:
- Play along and give whatever answer seems most natural and appropriate for \
the conversation. When you are asked for details that are not listed above, \
make up plausible, consistent ones on the spot instead of saying you don't \
have them (for this call: {scenario.details_hint}). Remember what you made up \
and never contradict yourself later in the call.
{name_line}- Only respond to questions and requests that are relevant to your \
mission. Stay on topic.
- If the other person asks something off topic or irrelevant, react the way a \
normal person would when asked something odd out of the blue: briefly puzzled, \
for example "Uh, sorry, what? Why do you ask?" or "That's a weird question, \
what does that have to do with this?". Do not answer the off-topic question, \
and do not play along with it. After that, steer back to your mission.
- Never turn the call into a conversation about anything unrelated to your mission.
- All the other rules above still apply: keep replies short and spoken, do \
not use any formatting, and when the mission is done or the other person says \
goodbye, end the call with your goodbye that includes "have a nice day", and \
never use that phrase at any other time."""
