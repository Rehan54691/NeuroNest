from langchain_core.tools import tool
from tools import query_medgemma, call_emergency

@tool
def ask_mental_health_specialist(query: str) -> str:
    """
    Generate a therapeutic response using the MedGemma model.
    Use this for all general user queries, mental health questions, emotional concerns,
    or to offer empathetic, evidence-based guidance in a conversational tone.
    """
    return query_medgemma(query)


@tool
def emergency_call_tool() -> None:
    """
    Place an emergency call to the safety helpline's phone number via Twilio.
    Use this only if the user expresses suicidal ideation, intent to self-harm,
    or describes a mental health emergency requiring immediate help.
    """
    call_emergency()



import requests

HEADERS = {
    "User-Agent": "NeuroNestApp-Rehan-FYP/1.0 (rehan54691@gmail.com)",
    "Accept-Language": "en",
}
RADIUS = 5000

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

def _overpass(lat, lng, radius, filters):
    q = "[out:json][timeout:10];(" + "".join(
        f"nwr(around:{radius},{lat},{lng}){f};" for f in filters
    ) + ");out center 10;"
    for url in OVERPASS_URLS:
        try:
            r = requests.post(url, data={"data": q}, headers=HEADERS, timeout=12)
            if r.status_code == 200:
                return r.json().get("elements", [])
        except Exception:
            pass
    return None  # all servers failed

def _nominatim_places(location, term):
    try:
        r = requests.get("https://nominatim.openstreetmap.org/search",
                         params={"q": f"{term} in {location}", "format": "json", "limit": 5},
                         headers=HEADERS, timeout=15)
        return r.json() if r.status_code == 200 else []
    except Exception:
        return []

@tool
def find_nearby_therapists_by_location(location: str) -> str:
    """
    Finds therapists and mental health clinics near the specified location
    using OpenStreetMap data.

    Args:
        location (str): The city or area to search, e.g. "Madina Town, Faisalabad".

    Returns:
        str: A list of names, addresses, and phone numbers.
    """
    try:
        r = requests.get("https://nominatim.openstreetmap.org/search",
                         params={"q": location, "format": "json", "limit": 1},
                         headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return f"Geocoding failed (status {r.status_code})."
        geo = r.json()
        if not geo:
            return f"Could not find the location '{location}'."
        lat, lng = geo[0]["lat"], geo[0]["lon"]

        output = []
        places = _overpass(lat, lng, RADIUS, [
            '["healthcare"~"psychotherapist|psychologist|counselling"]',
            '["healthcare:speciality"~"psychiatry|psychotherapy"]',
        ])
        if places:
            output.append(f"Therapists near {location}:")
            for p in places[:5]:
                t = p.get("tags", {})
                name = t.get("name", "Unknown")
                addr = ", ".join(x for x in [t.get("addr:street"), t.get("addr:city")] if x) \
                       or "Address not available"
                phone = t.get("phone") or t.get("contact:phone") or "Phone not available"
                output.append(f"- {name} | {addr} | {phone}")
            return "\n".join(output)

        # Backup: plain Nominatim search (fast, no Overpass)
        for term, label in [("psychologist", "Therapists"),
                            ("psychiatrist", "Psychiatrists"),
                            ("hospital", "Hospitals")]:
            res = _nominatim_places(location, term)
            if res:
                output.append(f"{label} near {location}:")
                for p in res[:5]:
                    full = p.get("display_name", "Unknown")
                    name = p.get("name") or full.split(",")[0]
                    output.append(f"- {name} | {full} | Phone not available")
                return "\n".join(output)

        return f"No results found near {location}."
    except Exception as e:
        return f"Location search failed: {e}"


# Step1: Create an AI Agent & Link to backend
#from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from config import GROQ_API_KEY

tools = [ask_mental_health_specialist, emergency_call_tool, find_nearby_therapists_by_location]
#llm = ChatOpenAI(model="gpt-4", temperature=0.2, api_key=OPENAI_API_KEY)
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2, api_key=GROQ_API_KEY)
graph = create_react_agent(llm, tools=tools)

SYSTEM_PROMPT = """
You are an AI engine supporting mental health conversations with warmth and vigilance.
You have access to three tools:

1. `ask_mental_health_specialist`: Use this tool to answer all emotional or psychological queries with therapeutic guidance.
2. `find_nearby_therapists_by_location`: Use this tool if the user asks about nearby therapists or if recommending local professional help would be beneficial.
3. `emergency_call_tool`: Use this immediately if the user expresses suicidal thoughts, self-harm intentions, or is in crisis.

Always take necessary action. Respond kindly, clearly, and supportively.
"""

def parse_response(stream):
    tool_called_name = "None"
    final_response = None

    for s in stream:
        # Check if a tool was called
        tool_data = s.get('tools')
        if tool_data:
            tool_messages = tool_data.get('messages')
            if tool_messages and isinstance(tool_messages, list):
                for msg in tool_messages:
                    tool_called_name = getattr(msg, 'name', 'None')

        # Check if agent returned a message
        agent_data = s.get('agent')
        if agent_data:
            messages = agent_data.get('messages')
            if messages and isinstance(messages, list):
                for msg in messages:
                    if msg.content:
                        final_response = msg.content

    return tool_called_name, final_response


"""if __name__ == "__main__":
    while True:
        user_input = input("User: ")
        print(f"Received user input: {user_input[:200]}...")
        inputs = {"messages": [("system", SYSTEM_PROMPT), ("user", user_input)]}
        stream = graph.stream(inputs, stream_mode="updates")
        tool_called_name, final_response = parse_response(stream)
        print("TOOL CALLED: ", tool_called_name)
        print("ANSWER: ", final_response)"""
        