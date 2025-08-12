# study_chatbot.py
import os
import random
from typing import List, Dict
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langgraph.graph import StateGraph, END

# ============================
# Load environment variables
# ============================
load_dotenv()  # Reads .env and sets OPENAI_API_KEY

# ============================
# Load stored vector database
# ============================
vectorstore = Chroma(
    persist_directory="vectorstore",
    embedding_function=OpenAIEmbeddings()
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# ============================
# State definition
# ============================
class State(Dict):
    messages: List[dict]
    score: int
    total_questions: int
    correct_answer: str
    topic_filter: str

graph = StateGraph(State)

# ============================
# Q&A Node
# ============================
def answer_node(state: State):
    question = state["messages"][-1]["content"]
    result = qa_chain({"query": question})

    sources = [doc.metadata.get("source", "Unknown") for doc in result["source_documents"]]
    citations = "\nSources:\n" + "\n".join(set(sources))
    answer = result["result"] + citations

    state["messages"].append({"role": "assistant", "content": answer})
    return state

# ============================
# Quiz Node
# ============================
def quiz_node(state: State):
    docs_data = vectorstore.get(include=["metadatas", "documents"])
    docs = docs_data["documents"]
    metas = docs_data["metadatas"]

    if state.get("topic_filter"):
        filtered = [
            (doc, meta) for doc, meta in zip(docs, metas)
            if state["topic_filter"].lower() in str(meta.get("source", "")).lower()
               or state["topic_filter"].lower() in doc.lower()
        ]
        if not filtered:
            state["messages"].append({"role": "assistant", "content": f"No notes found for topic '{state['topic_filter']}'."})
            return state
        random_doc, _ = random.choice(filtered)
    else:
        random_doc = random.choice(docs)

    quiz_prompt = f"Create one clear study question based on the following text:\n\n{random_doc}"
    quiz_question = llm.invoke(quiz_prompt).content

    state["messages"].append({"role": "assistant", "content": f"📖 QUIZ: {quiz_question}"})
    state["correct_answer"] = random_doc
    return state

# ============================
# Check Answer Node
# ============================
def check_quiz_answer(state: State):
    user_answer = state["messages"][-1]["content"]
    correct_info = state["correct_answer"]

    check_prompt = f"Compare the user's answer:\n{user_answer}\n\nwith the correct information:\n{correct_info}\n\nSay if it's correct or not, and explain briefly."
    feedback = llm.invoke(check_prompt).content

    if "correct" in feedback.lower():
        state["score"] += 1

    state["total_questions"] += 1
    feedback += f"\n\n✅ Score: {state['score']}/{state['total_questions']}"
    state["messages"].append({"role": "assistant", "content": feedback})
    return state

# ============================
# Hint Node
# ============================
def hint_node(state: State):
    correct_info = state["correct_answer"]
    hint_prompt = f"From the following text, create a short hint (no direct answer) that will help answer a quiz question:\n\n{correct_info}"
    hint = llm.invoke(hint_prompt).content
    state["messages"].append({"role": "assistant", "content": f"💡 HINT: {hint}"})
    return state

# ============================
# Build Graph
# ============================
graph.add_node("answer", answer_node)
graph.add_node("quiz", quiz_node)
graph.add_node("check_quiz", check_quiz_answer)
graph.add_node("hint", hint_node)

graph.add_edge("answer", END)
graph.add_edge("quiz", "check_quiz")
graph.add_edge("check_quiz", END)
graph.add_edge("hint", END)

graph.set_entry_point("answer")

app = graph.compile()

# ============================
# Chat Loop
# ============================
chat_history = []
score = 0
total = 0
topic_filter = ""

print("📚 Study Chatbot — Modes: (1) Ask questions, (2) Quiz me, (exit to quit)")

while True:
    mode = input("\nChoose mode (1=Q&A, 2=Quiz, exit=quit): ").strip().lower()
    if mode in ["exit", "quit"]:
        break

    if mode == "1":
        question = input("You: ")
        chat_history.append({"role": "user", "content": question})
        state = {"messages": chat_history, "score": score, "total_questions": total, "topic_filter": ""}
        output = app.invoke(state, start="answer")
        reply = output["messages"][-1]["content"]
        chat_history.append({"role": "assistant", "content": reply})
        print("\nBot:", reply)

    elif mode == "2":
        topic_filter = input("Enter topic (or press Enter for any): ").strip()
        state = {"messages": [], "score": score, "total_questions": total, "topic_filter": topic_filter}
        quiz_state = app.invoke(state, start="quiz")
        quiz_question = quiz_state["messages"][-1]["content"]
        print("\nBot:", quiz_question)

        if quiz_question.startswith("No notes found"):
            continue

        while True:
            user_ans = input("You (or type 'hint'): ").strip()
            if user_ans.lower() == "hint":
                hint_state = {"messages": [], "correct_answer": quiz_state["correct_answer"]}
                hint_result = app.invoke(hint_state, start="hint")
                print("\nBot:", hint_result["messages"][-1]["content"])
                continue
            quiz_state["messages"].append({"role": "user", "content": user_ans})
            quiz_state["score"] = score
            quiz_state["total_questions"] = total
            checked_state = app.invoke(quiz_state, start="check_quiz")
            feedback = checked_state["messages"][-1]["content"]
            print("\nBot:", feedback)
            score = checked_state["score"]
            total = checked_state["total_questions"]
            break

print("\nGoodbye! 👋")
