"""
MindForge Labs - AI Test Generator
Run:
    python -m pip install -r requirements.txt
    streamlit run mindforge_test_app_v2_ollama.py

Uses a locally running Ollama model through LangChain's ChatOllama integration.

Settings (read from Streamlit Cloud Secrets first, then from .env):
    OLLAMA_MODEL        - local model name; defaults to qwen2.5:3b
    OLLAMA_BASE_URL     - Ollama server URL; defaults to http://localhost:11434
    PROFESSOR_PASSWORD  - password for the Professor page (required)
    EXAM_OPEN           - "true" or "false"; "false" closes the Student page

Local (.env) example:
    OLLAMA_MODEL=qwen2.5:3b
    OLLAMA_BASE_URL=http://localhost:11434
    PROFESSOR_PASSWORD=your_password
    EXAM_OPEN=true

Ollama must be running on the same machine as this app (or at the configured
OLLAMA_BASE_URL). A local Ollama instance on your laptop is not automatically
reachable from Streamlit Community Cloud or another remote hosting service.
"""

import datetime as dt
import io
import json
import os
import random
import re
import sqlite3

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_ollama import ChatOllama


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

load_dotenv()


def read_setting(name, default=None):
    """
    Read a setting from Streamlit Cloud Secrets first, then from .env /
    environment variables. Works both locally and on Streamlit Cloud.
    """
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        # No secrets file locally - fall back to .env
        pass
    return os.getenv(name, default)


PASS_MARK = 60.0
DB_FILE = "mindforge.db"

# Ollama runs locally; no API key is required.
OLLAMA_MODEL = read_setting("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_BASE_URL = read_setting("OLLAMA_BASE_URL", "http://localhost:11434")

# No hard-coded fallback: the code is in a public GitHub repo, so the
# password must only live in .env (local) or Secrets (Streamlit Cloud).
PROFESSOR_PASSWORD = read_setting("PROFESSOR_PASSWORD")


def exam_is_open():
    """Exam switch: set EXAM_OPEN to "false" in Secrets/.env to close it."""
    value = str(read_setting("EXAM_OPEN", "true")).strip().lower()
    return value in ("true", "yes", "1", "on", "open")


# ---------------------------------------------------------------------
# DATABASE
# ---------------------------------------------------------------------

def get_connection():
    connection = sqlite3.connect(DB_FILE)
    connection.row_factory = sqlite3.Row

    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS tests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            questions TEXT NOT NULL,
            created TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            test_id INTEGER NOT NULL,
            student TEXT NOT NULL,
            answers TEXT NOT NULL,
            score INTEGER NOT NULL,
            total INTEGER NOT NULL,
            pct REAL NOT NULL,
            passed INTEGER NOT NULL,
            feedback TEXT,
            created TEXT NOT NULL,
            FOREIGN KEY(test_id) REFERENCES tests(id)
        );
        """
    )
    return connection


def current_time():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------------
# OLLAMA CONNECTION (LANGCHAIN)
# ---------------------------------------------------------------------

def ollama_ready():
    """
    Check whether the configured Ollama server is reachable.
    This does not guarantee that the selected model is downloaded;
    Ollama will report that when the first request is made.
    """
    try:
        import requests
        response = requests.get(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags",
            timeout=5,
        )
        return response.status_code == 200
    except Exception:
        return False


def call_ollama(prompt, as_json=False, temperature=0.2):
    """Send a prompt to the locally running Ollama model using LangChain."""
    if not ollama_ready():
        raise RuntimeError(
            "Ollama is not reachable. Start Ollama and check "
            "OLLAMA_BASE_URL (default: http://localhost:11434)."
        )

    model_arguments = {
        "model": OLLAMA_MODEL,
        "base_url": OLLAMA_BASE_URL,
        "temperature": temperature,
    }

    # Ask Ollama for JSON format when generating MCQ data.
    if as_json:
        model_arguments["format"] = "json"

    llm = ChatOllama(**model_arguments)
    response = llm.invoke(prompt)
    content = response.content

    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )

    if not content:
        raise ValueError("Ollama returned an empty response.")

    return str(content).strip()


# ---------------------------------------------------------------------
# QUESTION GENERATION
# ---------------------------------------------------------------------

def build_question_prompt(topic, number_of_questions, previous_questions=None):
    prompt = f"""
You are an experienced computer science professor creating an educational
multiple-choice assessment.

Create exactly {number_of_questions} MCQs about this topic:
"{topic}"

Requirements:
1. Questions must be beginner-friendly to intermediate.
2. Use approximately 60% Beginner and 40% Intermediate questions.
3. Cover different relevant subtopics.
4. Each question must have exactly four distinct options.
5. There must be exactly one correct option.
6. The "answer" field must be a zero-based integer: 0, 1, 2, or 3.
7. Provide a clear explanation of why the correct answer is correct.
8. For programming topics, include some short code-output questions where suitable.
9. Do not create ambiguous questions.
10. For any question containing Python/code, preserve the code on separate lines.
11. Put every code snippet inside a Markdown fenced code block using ```python and ```.
12. Use real line breaks and correct indentation inside code snippets. Never join separate statements on one line.
13. Keep the question wording outside the code block, and do not place code snippets inside a long sentence.
14. Do not include markdown or text outside the JSON. Markdown formatting is allowed inside the "q" string only when needed for code snippets.

Return exactly this JSON structure:
{{
  "questions": [
    {{
      "q": "Question text",
      "options": ["Option 1", "Option 2", "Option 3", "Option 4"],
      "answer": 0,
      "subtopic": "Short subtopic name",
      "difficulty": "Beginner",
      "explanation": "Explanation of the correct answer"
    }}
  ]
}}
"""

    if previous_questions:
        prompt += (
            "\nAvoid repeating or rephrasing these earlier questions:\n"
            + "\n".join(f"- {question}" for question in previous_questions[-30:])
        )

    return prompt


def parse_questions(raw_text):
    """Parse and perform basic structural validation on generated JSON."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    data = json.loads(cleaned)

    if isinstance(data, dict):
        data = data.get("questions", [])

    if not isinstance(data, list):
        raise ValueError("The model did not return a questions list.")

    valid_questions = []
    seen_questions = set()

    for item in data:
        if not isinstance(item, dict):
            continue

        try:
            question_text = str(item["q"]).strip()
            options = [str(option).strip() for option in item["options"]]
            answer_index = int(item["answer"])
            subtopic = str(item.get("subtopic", "General")).strip()
            difficulty_raw = str(item.get("difficulty", "Beginner")).strip().lower()
            explanation = str(item.get("explanation", "")).strip()

            normalized_question = question_text.lower()

            if not question_text or normalized_question in seen_questions:
                continue

            if len(options) != 4:
                continue

            if any(not option for option in options):
                continue

            if len({option.lower() for option in options}) != 4:
                continue

            if answer_index not in (0, 1, 2, 3):
                continue

            if not explanation:
                continue

            if difficulty_raw.startswith("inter"):
                difficulty = "Intermediate"
            elif difficulty_raw.startswith("begin"):
                difficulty = "Beginner"
            else:
                continue

            seen_questions.add(normalized_question)

            valid_questions.append(
                {
                    "q": question_text,
                    "options": options,
                    "answer": answer_index,
                    "subtopic": subtopic or "General",
                    "difficulty": difficulty,
                    "explanation": explanation,
                }
            )

        except (KeyError, TypeError, ValueError):
            continue

    return valid_questions


def shuffle_options(question):
    """Shuffle options while preserving the correct answer."""
    correct_option = question["options"][question["answer"]]
    options = question["options"].copy()
    random.shuffle(options)

    question["options"] = options
    question["answer"] = options.index(correct_option)
    return question


def verify_question(question):
    """
    Ask the model to independently answer the question.
    Returns True if its answer agrees with the generated answer key.
    """
    letters = ["A", "B", "C", "D"]

    prompt = (
        "Solve this multiple-choice question. "
        "Reply with only one letter: A, B, C, or D.\n\n"
        + question["q"]
        + "\n"
        + "\n".join(
            f"{letters[index]}. {option}"
            for index, option in enumerate(question["options"])
        )
    )

    try:
        response = call_ollama(prompt, temperature=0.0)
        match = re.search(r"\b([ABCD])\b", response.upper())

        if not match:
            return False

        model_answer = letters.index(match.group(1))
        return model_answer == question["answer"]

    except Exception:
        # A failed self-check is not proof that the answer is wrong.
        # The professor must still review every answer key.
        return True


def generate_questions(topic, number_of_questions, progress_bar=None, verify=True):
    """
    Generate questions in batches of five.
    Returns (questions, message).
    """
    if not ollama_ready():
        return [], (
            "Ollama is not configured. Add it to .env and restart the application."
        )

    questions = []
    seen = set()
    # Allow enough batches for larger assessments, with extra retries for invalid or duplicate questions.
    maximum_attempts = 12 + ((number_of_questions + 4) // 5)
    attempts = 0
    last_error = ""

    while len(questions) < number_of_questions and attempts < maximum_attempts:
        attempts += 1
        batch_size = min(5, number_of_questions - len(questions))

        try:
            prompt = build_question_prompt(
                topic,
                batch_size,
                [question["q"] for question in questions],
            )
            raw_response = call_ollama(prompt, as_json=True, temperature=0.3)
            batch = parse_questions(raw_response)

            for question in batch:
                question_key = question["q"].lower()

                if question_key not in seen and len(questions) < number_of_questions:
                    seen.add(question_key)
                    questions.append(shuffle_options(question))

            if progress_bar:
                progress_bar(
                    min(len(questions) / number_of_questions, 1.0),
                    text=f"Generated {len(questions)} of {number_of_questions} questions",
                )

        except Exception as error:
            last_error = str(error)

    if len(questions) != number_of_questions:
        message = (
            f"Generated only {len(questions)} valid questions out of "
            f"{number_of_questions}. Please try generating again."
        )
        if last_error:
            message += f" Last error: {last_error}"
        return questions, message

    if verify:
        for index, question in enumerate(questions):
            question["flag"] = not verify_question(question)

            if progress_bar:
                progress_bar(
                    (index + 1) / len(questions),
                    text=f"Checking answer keys: {index + 1}/{len(questions)}",
                )

    return questions, ""


# ---------------------------------------------------------------------
# SCORING AND PERFORMANCE ANALYSIS
# ---------------------------------------------------------------------

def has_passed(percentage):
    """A score of exactly 60% is a pass."""
    return percentage >= PASS_MARK


def score_test(questions, answers):
    rows = []

    for index, question in enumerate(questions):
        selected_index = answers[index] if index < len(answers) else None

        selected_text = (
            question["options"][selected_index]
            if selected_index is not None
            else "(Not attempted)"
        )

        correct_text = question["options"][question["answer"]]

        rows.append(
            {
                "question": question["q"],
                "subtopic": question["subtopic"],
                "difficulty": question["difficulty"],
                "selected_answer": selected_text,
                "correct_answer": correct_text,
                "explanation": question["explanation"],
                "correct": selected_index == question["answer"],
            }
        )

    return pd.DataFrame(rows)


def performance_breakdown(dataframe, column):
    result = dataframe.groupby(column)["correct"].agg(["sum", "count"])
    result["accuracy %"] = (
        result["sum"] / result["count"] * 100
    ).round(1)

    return result.rename(
        columns={"sum": "correct", "count": "total"}
    )


def generate_feedback(student_name, topic, percentage, subtopic_results):
    stats = subtopic_results["accuracy %"].to_dict()
    result_text = "PASS" if has_passed(percentage) else "FAIL"

    prompt = f"""
You are an encouraging student performance evaluator.

Write personalized feedback for:
Student: {student_name}
Assessment topic: {topic}
Score: {percentage:.1f}%
Result: {result_text}
Passing requirement: 60% or above
Subtopic accuracy: {stats}

Include:
1. Two specific strengths based on the subtopic scores.
2. Two areas needing improvement based on the subtopic scores.
3. A practical three-step study plan.

Do not invent performance details. Keep the feedback under 120 words.
"""

    try:
        return call_ollama(prompt, temperature=0.3)
    except Exception:
        strong_topics = [name for name, score in stats.items() if score >= 75]
        weak_topics = [name for name, score in stats.items() if score < 60]

        feedback = (
            f"{student_name} scored {percentage:.1f}% and "
            f"the result is {result_text}. "
        )

        if strong_topics:
            feedback += "Strengths: " + ", ".join(strong_topics) + ". "

        if weak_topics:
            feedback += "Topics to revise: " + ", ".join(weak_topics) + ". "

        feedback += (
            "Study plan: revise the weak concepts, practise related questions, "
            "and attempt another assessment."
        )

        return feedback


# ---------------------------------------------------------------------
# REPORT DISPLAY
# ---------------------------------------------------------------------

def show_performance_report(student_name, topic, date, dataframe, feedback):
    total_questions = len(dataframe)
    correct_answers = int(dataframe["correct"].sum())
    percentage = (correct_answers / total_questions * 100) if total_questions else 0
    incorrect_answers = total_questions - correct_answers

    st.header(f"Performance Report: {student_name}")
    st.caption(
        f"Student: {student_name} | Topic: {topic} | Date: {date}"
    )

    column1, column2, column3 = st.columns(3)
    column1.metric("Score", f"{correct_answers}/{total_questions}")
    column2.metric("Percentage", f"{percentage:.1f}%")
    column3.metric(
        "Result",
        "PASS" if has_passed(percentage) else "FAIL",
    )

    column4, column5 = st.columns(2)
    column4.metric("Correct answers", correct_answers)
    column5.metric("Incorrect / unattempted", incorrect_answers)

    subtopic_results = performance_breakdown(dataframe, "subtopic")

    st.subheader("Subtopic performance")
    st.bar_chart(subtopic_results["accuracy %"])
    st.dataframe(subtopic_results, use_container_width=True)

    st.subheader("Difficulty-wise performance")
    st.dataframe(
        performance_breakdown(dataframe, "difficulty"),
        use_container_width=True,
    )

    strengths = subtopic_results[
        subtopic_results["accuracy %"] >= 75
    ].index.tolist()

    weaknesses = subtopic_results[
        subtopic_results["accuracy %"] < 60
    ].index.tolist()

    st.subheader("Strengths and areas for improvement")

    st.success(
        "Strengths: " + (", ".join(strengths) if strengths else "No strong area identified yet.")
    )

    if weaknesses:
        st.warning("Needs improvement: " + ", ".join(weaknesses))
    else:
        st.success("No subtopic below 60%. Keep practising.")

    st.subheader("Personalized feedback")
    st.info(feedback or "No feedback available.")

    st.subheader("Incorrect and unattempted answers")

    incorrect_rows = dataframe[~dataframe["correct"]]

    if incorrect_rows.empty:
        st.write("All questions were answered correctly.")
    else:
        for row_index, row in incorrect_rows.iterrows():
            with st.expander(f"Question {row_index + 1}"):
                st.markdown(row["question"])
                st.write(f"Your answer: {row['selected_answer']}")
                st.write(f"Correct answer: {row['correct_answer']}")
                st.write(f"Explanation: {row['explanation']}")


# ---------------------------------------------------------------------
# PROFESSOR INTERFACE
# ---------------------------------------------------------------------

def display_answer_key(questions):
    for index, question in enumerate(questions, start=1):
        warning = "⚠️ " if question.get("flag") else ""

        with st.expander(
            f"{warning}Q{index}. {question['subtopic']} | {question['difficulty']}"
        ):
            st.markdown(question["q"])

            if question.get("flag"):
                st.warning(
                    "The model's independent self-check disagreed with this answer. "
                    "Please verify it manually."
                )

            for option_index, option in enumerate(question["options"]):
                prefix = "✅ " if option_index == question["answer"] else "▫️ "
                st.write(prefix + option)

            st.caption(question["explanation"])


def professor_page():
    st.sidebar.subheader("Professor access")

    if not PROFESSOR_PASSWORD:
        st.error(
            "Professor password is not configured. Add PROFESSOR_PASSWORD to "
            ".env (local) or to Secrets (Streamlit Cloud)."
        )
        return

    entered_password = st.sidebar.text_input(
        "Professor password",
        type="password",
        key="professor_password_input",
    )

    if entered_password != PROFESSOR_PASSWORD:
        st.info("Enter the correct professor password in the sidebar.")
        return

    st.success("Professor access granted.")

    if exam_is_open():
        st.info(
            "Exam status: OPEN — students can take tests. "
            "To close it, set EXAM_OPEN = \"false\" in Secrets."
        )
    else:
        st.warning(
            "Exam status: CLOSED — students see a 'closed' message. "
            "To reopen it, set EXAM_OPEN = \"true\" in Secrets."
        )

    create_tab, results_tab = st.tabs(["Create Test", "Results"])

    with create_tab:
        st.subheader("Generate a new assessment")

        topic = st.text_input(
            "Test topic",
            placeholder="Example: Python Programming",
        )

        number_of_questions = st.number_input(
            "Number of questions",
            min_value=1,
            max_value=100,
            value=25,
            step=1,
            help="Choose any number from 1 to 100 for this assessment.",
        )

        verify_answers = st.checkbox(
            f"Self-check generated answer keys (uses {int(number_of_questions)} additional local Ollama calls)",
            value=False,
        )

        if st.button("Generate Questions", type="primary"):
            if not topic.strip():
                st.error("Please enter an assessment topic.")
            else:
                progress = st.progress(0.0)
                questions, message = generate_questions(
                    topic.strip(),
                    int(number_of_questions),
                    progress_bar=progress.progress,
                    verify=verify_answers,
                )
                progress.empty()

                st.session_state["draft"] = {
                    "topic": topic.strip(),
                    "questions": questions,
                    "target_count": int(number_of_questions),
                    "id": dt.datetime.now().timestamp(),
                }

                if message:
                    st.error(message)

        draft = st.session_state.get("draft")

        if draft and draft["questions"]:
            questions = draft["questions"]
            target_count = draft.get("target_count", len(questions))
            st.subheader(
                f"Draft: {draft['topic']} ({len(questions)} questions)"
            )

            flagged_count = sum(
                1 for question in questions if question.get("flag")
            )

            if flagged_count:
                st.warning(
                    f"{flagged_count} question(s) need manual answer-key review."
                )

            for index, question in enumerate(questions):
                warning = "⚠️ " if question.get("flag") else ""

                with st.expander(
                    f"{warning}Q{index + 1}. {question['subtopic']} | {question['difficulty']}"
                ):
                    st.markdown(question["q"])

                    for option_index, option in enumerate(question["options"]):
                        prefix = "✅ " if option_index == question["answer"] else "▫️ "
                        st.write(prefix + option)

                    st.caption(question["explanation"])

                    st.checkbox(
                        "Remove this question",
                        key=f"remove_{draft['id']}_{index}",
                    )

            kept_questions = [
                question
                for index, question in enumerate(questions)
                if not st.session_state.get(
                    f"remove_{draft['id']}_{index}",
                    False,
                )
            ]

            st.write(
                f"Questions remaining: {len(kept_questions)} / {target_count}"
            )

            if len(kept_questions) != target_count:
                st.warning(
                    f"The assessment must contain exactly {target_count} questions. "
                    f"Do not publish until you have {target_count} approved questions."
                )

            if st.button("Publish Test", type="primary"):
                if len(kept_questions) != target_count:
                    st.error(
                        f"Cannot publish: exactly {target_count} questions are required."
                    )
                elif flagged_count:
                    st.error(
                        "Please manually review all flagged answer keys before publishing."
                    )
                else:
                    for question in kept_questions:
                        question.pop("flag", None)

                    with get_connection() as connection:
                        connection.execute(
                            """
                            INSERT INTO tests(topic, questions, created)
                            VALUES (?, ?, ?)
                            """,
                            (
                                draft["topic"],
                                json.dumps(kept_questions),
                                current_time(),
                            ),
                        )

                    st.session_state.pop("draft", None)
                    st.success(
                        f"Assessment published successfully with {target_count} questions."
                    )

    with results_tab:
        with get_connection() as connection:
            tests = connection.execute(
                "SELECT * FROM tests ORDER BY id DESC"
            ).fetchall()

        if not tests:
            st.info("No assessments have been published yet.")
            return

        test_labels = {
            test["id"]: f"Test {test['id']}: {test['topic']}"
            for test in tests
        }

        selected_test_id = st.selectbox(
            "Select assessment",
            list(test_labels.keys()),
            format_func=test_labels.get,
        )

        selected_test = next(
            test for test in tests if test["id"] == selected_test_id
        )

        questions = json.loads(selected_test["questions"])

        with st.expander("View professor answer key"):
            display_answer_key(questions)

        with get_connection() as connection:
            attempts = connection.execute(
                """
                SELECT * FROM attempts
                WHERE test_id = ?
                ORDER BY id
                """,
                (selected_test_id,),
            ).fetchall()

        if not attempts:
            st.info("No students have attempted this assessment yet.")
            return

        # Build one compact row for each submitted attempt.
        # If a student has attempted more than once, each attempt is kept
        # as a separate record so the professor can track progress.
        master_rows = []
        individual_dataframes = {}

        for attempt in attempts:
            student_dataframe = score_test(
                questions,
                json.loads(attempt["answers"]),
            )
            individual_dataframes[attempt["id"]] = student_dataframe

            student_subtopics = performance_breakdown(
                student_dataframe,
                "subtopic",
            )

            strengths = student_subtopics[
                student_subtopics["accuracy %"] >= 75
            ].index.tolist()

            improvement_areas = student_subtopics[
                student_subtopics["accuracy %"] < 60
            ].index.tolist()

            master_rows.append(
                {
                    "Student": attempt["student"],
                    "Score": f"{attempt['score']}/{attempt['total']}",
                    "Percentage": round(attempt["pct"], 1),
                    "Result": "PASS" if attempt["passed"] else "FAIL",
                    "Strong areas": ", ".join(strengths) if strengths else "—",
                    "Needs improvement": (
                        ", ".join(improvement_areas)
                        if improvement_areas else "—"
                    ),
                    "Date": attempt["created"],
                    "Attempt ID": attempt["id"],
                }
            )

        master_report = pd.DataFrame(master_rows)
        total_students = master_report["Student"].nunique()
        pass_count = int((master_report["Result"] == "PASS").sum())
        fail_count = int((master_report["Result"] == "FAIL").sum())

        st.subheader("Class performance overview")
        metric1, metric2, metric3, metric4 = st.columns(4)
        metric1.metric("Student attempts", len(attempts))
        metric2.metric("Unique students", total_students)
        metric3.metric("Passed", pass_count)
        metric4.metric("Failed", fail_count)

        st.subheader("Class Performance Master Report")
        st.caption(
            "One row per assessment attempt. Strong areas are subtopics with "
            "75% or higher accuracy; improvement areas are below 60%."
        )

        st.dataframe(
            master_report[
                [
                    "Student",
                    "Score",
                    "Percentage",
                    "Result",
                    "Strong areas",
                    "Needs improvement",
                    "Date",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        # CSV download
        csv_data = master_report.to_csv(index=False).encode("utf-8-sig")
        download_col1, download_col2 = st.columns(2)

        download_col1.download_button(
            "Download class report (CSV)",
            data=csv_data,
            file_name=f"mindforge_class_report_test_{selected_test_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        # Excel workbook with a master sheet and a subtopic analysis sheet.
        excel_buffer = io.BytesIO()
        class_subtopic_rows = []

        for attempt in attempts:
            student_dataframe = individual_dataframes[attempt["id"]]
            topic_breakdown = performance_breakdown(
                student_dataframe,
                "subtopic",
            ).reset_index()
            topic_breakdown.insert(0, "Student", attempt["student"])
            topic_breakdown.insert(1, "Attempt ID", attempt["id"])
            class_subtopic_rows.append(topic_breakdown)

        all_subtopic_results = pd.concat(
            class_subtopic_rows,
            ignore_index=True,
        )

        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            master_report.to_excel(
                writer,
                sheet_name="Class Master Report",
                index=False,
            )
            all_subtopic_results.to_excel(
                writer,
                sheet_name="Student Subtopic Analysis",
                index=False,
            )

        download_col2.download_button(
            "Download class report (Excel)",
            data=excel_buffer.getvalue(),
            file_name=f"mindforge_class_report_test_{selected_test_id}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

        st.subheader("Class performance by subtopic")
        all_student_data = pd.concat(
            list(individual_dataframes.values()),
            ignore_index=True,
        )
        class_subtopic_summary = performance_breakdown(
            all_student_data,
            "subtopic",
        ).sort_values("accuracy %")

        st.dataframe(
            class_subtopic_summary,
            use_container_width=True,
        )

        st.subheader("Individual student report")
        attempt_labels = {
            attempt["id"]: (
                f"{attempt['student']} - Attempt {attempt['id']}"
            )
            for attempt in attempts
        }

        selected_attempt_id = st.selectbox(
            "Select student attempt",
            list(attempt_labels.keys()),
            format_func=attempt_labels.get,
        )

        selected_attempt = next(
            attempt
            for attempt in attempts
            if attempt["id"] == selected_attempt_id
        )

        report_dataframe = individual_dataframes[selected_attempt_id]

        show_performance_report(
            selected_attempt["student"],
            selected_test["topic"],
            selected_attempt["created"],
            report_dataframe,
            selected_attempt["feedback"],
        )


# ---------------------------------------------------------------------
# STUDENT INTERFACE
# ---------------------------------------------------------------------

def student_page():
    with get_connection() as connection:
        tests = connection.execute(
            "SELECT * FROM tests ORDER BY id DESC"
        ).fetchall()

    if not tests:
        st.info(
            "No tests are available yet. Ask your professor to publish an assessment."
        )
        return

    st.subheader("Student Assessment")

    student_name = st.text_input(
        "Your full name",
        placeholder="Enter your full name",
    )

    test_labels = {
        test["id"]: f"Test {test['id']}: {test['topic']}"
        for test in tests
    }

    selected_test_id = st.selectbox(
        "Choose an assessment",
        list(test_labels.keys()),
        format_func=test_labels.get,
    )

    selected_test = next(
        test for test in tests if test["id"] == selected_test_id
    )

    questions = json.loads(selected_test["questions"])

    st.write(
        f"Total questions: {len(questions)} | "
        f"Passing requirement: {PASS_MARK:.0f}% or above"
    )

    with st.form(f"student_test_{selected_test_id}"):
        selected_answers = []

        for index, question in enumerate(questions):
            st.markdown(f"**Q{index + 1}.**")
            st.markdown(question["q"])

            answer = st.radio(
                "Select one answer:",
                question["options"],
                index=None,
                key=f"test_{selected_test_id}_question_{index}",
            )
            selected_answers.append(answer)

        submitted = st.form_submit_button(
            "Submit Assessment",
            type="primary",
        )

    if submitted:
        if not student_name.strip():
            st.error("Please enter your full name before submitting.")
            return

        # If the tutor closed the exam while a student was writing it,
        # do not accept the submission.
        if not exam_is_open():
            st.error("The exam has been closed. Your submission was not recorded.")
            return

        answer_indices = [
            question["options"].index(selected_answer)
            if selected_answer is not None
            else None
            for question, selected_answer in zip(
                questions,
                selected_answers,
            )
        ]

        result_dataframe = score_test(
            questions,
            answer_indices,
        )

        correct_count = int(result_dataframe["correct"].sum())
        total_count = len(questions)
        percentage = correct_count / total_count * 100

        subtopic_results = performance_breakdown(
            result_dataframe,
            "subtopic",
        )

        feedback = generate_feedback(
            student_name.strip(),
            selected_test["topic"],
            percentage,
            subtopic_results,
        )

        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO attempts (
                    test_id, student, answers, score, total,
                    pct, passed, feedback, created
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    selected_test_id,
                    student_name.strip(),
                    json.dumps(answer_indices),
                    correct_count,
                    total_count,
                    percentage,
                    int(has_passed(percentage)),
                    feedback,
                    current_time(),
                ),
            )

        st.session_state["last_result"] = {
            "student": student_name.strip(),
            "topic": selected_test["topic"],
            "date": current_time(),
            "dataframe": result_dataframe,
            "feedback": feedback,
            "test_id": selected_test_id,
        }

    last_result = st.session_state.get("last_result")

    if last_result and last_result["test_id"] == selected_test_id:
        show_performance_report(
            last_result["student"],
            last_result["topic"],
            last_result["date"],
            last_result["dataframe"],
            last_result["feedback"],
        )


# ---------------------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="MindForge Labs - AI Assessment",
        page_icon="🧠",
        layout="wide",
    )

    st.title("MindForge Labs: AI Test Generator")
    st.caption("AI-powered assessments and student performance evaluation")

    selected_role = st.sidebar.radio(
        "I am a",
        ["Student", "Professor"],
    )

    if selected_role == "Professor":
        # Professors can always log in, even when the exam is closed.
        professor_page()
    elif exam_is_open():
        student_page()
    else:
        st.warning(
            "The exam is now closed. Please contact your tutor."
        )

    st.sidebar.divider()

    if ollama_ready():
        st.sidebar.success(f"Ollama key configured: {OLLAMA_MODEL}")
        st.sidebar.caption(f"Ollama server: {OLLAMA_BASE_URL}")
    else:
        st.sidebar.error(
            "Ollama not found. Add it to .env and restart Streamlit."
        )


if __name__ == "__main__":
    main()
