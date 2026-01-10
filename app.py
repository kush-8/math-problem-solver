import streamlit as st
import math
import re
from langchain_groq import ChatGroq
from langchain_classic.chains import LLMChain, LLMMathChain
from langchain_core.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_classic.agents import initialize_agent, Tool, AgentType
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

## Set up Streamlit app
st.set_page_config(page_title="Text to Math Problem Solver and Data Search Assistant", page_icon="📔")
st.title("📔 Text to Math Problem Solver Using Google Gemma 2")

groq_api_key = st.sidebar.text_input(label="Groq API Key", type="password")

if not groq_api_key:
    st.warning("Please enter your Groq API key to use the app.")
    st.stop()

llm = ChatGroq(
    groq_api_key=groq_api_key, 
    model="openai/gpt-oss-20b", 
    model_kwargs={
        "tool_choice": "auto"
    }
)

## Initializing the tools 
wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    name="Wikipedia_Search",
    description="A tool for searching the internet to find the various information on the topic",
    func=wikipedia_wrapper.run
)

## Initializing the math tool
def safe_calculator(expression: str) -> str:
    """
    Safely evaluate basic math expressions.
    """
    try:
        # Allow only numbers and math operators
        if not re.match(r"^[0-9+\-*/(). ]+$", expression):
            return "Invalid mathematical expression."

        result = eval(expression, {"__builtins__": {}}, math.__dict__)
        return str(result)

    except Exception as e:
        return f"Math error: {str(e)}"

calculator = Tool(
    name="Calculator",
    func=safe_calculator,
    description="Use this tool to evaluate mathematical expressions like 40*25 or (10+5)/3"
)


prompt= """
You are a agent tasked for solving users mathematical question. Logically arrive at the solution and provide a detailed explanation 
and display it point wise for the question below.
Question: {question}
Answer: """

prompt_template = PromptTemplate(
    input_variables=["question"],
    template=prompt
)

## Combine all the tools into chain
chain = prompt_template | llm

def reasoning_fn(question: str):
    return chain.invoke({"question": question}).content

reasoning_tool = Tool(
    name="Reasoning_Tool",
    func=reasoning_fn,
    description="A tool for answering logic-based and reasoning questions."
)
tools = [wikipedia_tool, calculator, reasoning_tool]
llm = llm.bind_tools(tools)

## initialize the agents
assistant_agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CHAT_ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    handle_parsing_errors=True
)

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I'm a Math Chatbot, I can answer all your math questions. Ask me anything!"}
    ]

for msg in st.session_state.messages:
    if msg["role"] == "assistant":
        st.markdown(f"**🤖 Assistant:** {msg['content']}")
    else:
        st.markdown(f"**🧑 User:** {msg['content']}")

def generate_response(question, cb_handler=None):
    with st.spinner("Generating response..."):
        response = assistant_agent.invoke(question, callbacks=[cb_handler] if cb_handler else None)
    return response['output']

## Let's get the user input
question = st.text_input("Enter your math question here:", key="input")

if st.button("Submit", key="submit"):
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        st.markdown(f"**🧑 User:** {question}")

        st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)

        response = generate_response(question, cb_handler=st_cb)
        answer = response

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.markdown(f"**🤖 Assistant:** {answer}")
    else:
        st.warning("Please enter a question before submitting.")