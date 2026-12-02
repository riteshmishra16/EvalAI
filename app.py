"""
EvalAI - Integrated Streamlit Web Dashboard
With Inline Editable Cells (st.data_editor) for Students, Questions & Records
Run via:
  streamlit run app.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import streamlit as st
import pandas as pd
from src.predict import evaluate_answer
from src.database import SessionLocal, init_db
from src import crud

# Auto-initialize DB tables
init_db()

# Page Configuration
st.set_page_config(
    page_title="EvalAI - AI Exam Grader & Database",
    page_icon="🎓",
    layout="wide"
)

# App Header
st.title("🎓 EvalAI: Automated Exam Grader & Database Platform")
st.markdown(
    "Automated grading system powered by **XGBoost Machine Learning**, **Contradiction Detection**, "
    "**6-Component Rubrics**, and **Interactive Editable Database Cells**."
)

tab1, tab2 = st.tabs(["📝 Live Grader & GenAI Feedback", "📚 Database & Student Management"])

# =================================================================
# TAB 1: Live Grader & GenAI Feedback
# =================================================================
with tab1:
    st.sidebar.header("⚖️ Rubric Architecture (30/25/20/10/10/5)")
    st.sidebar.markdown(
        """
        - **Conceptual Correctness**: `30%`
        - **Key Concept Coverage**: `25%`
        - **Factual Accuracy**: `20%` *(Contradiction penalty)*
        - **Relevance**: `10%`
        - **Explanation Quality**: `10%`
        - **Completeness**: `5%`
        ---
        *Total: 100%*
        """
    )

    max_marks = st.sidebar.selectbox("Max Marks for Question:", [5, 10, 20, 100], index=1)

    # Preset Samples
    st.sidebar.subheader("💡 Select Test Case")
    sample_choice = st.sidebar.radio(
        "Choose a preset:",
        [
            "Custom Input",
            "Sample 1: ML Contradiction (Linear Regression)",
            "Sample 2: ML Correct Answer (Linear Regression)",
            "Sample 3: Science (Water Drops - Full Marks)",
            "Sample 4: Circular Question Rephrase (0 Marks)"
        ]
    )

    default_question = ""
    default_ref = ""
    default_student = ""

    if sample_choice == "Sample 1: ML Contradiction (Linear Regression)":
        default_question = "What is Linear Regression and how does it predict outcomes?"
        default_ref = "Linear regression is a supervised learning algorithm that models the relationship between dependent and independent variables using a best-fit line to predict continuous outcomes by minimizing mean squared error."
        default_student = "Linear regression is an unsupervised classification algorithm using decision trees to predict discrete groups."

    elif sample_choice == "Sample 2: ML Correct Answer (Linear Regression)":
        default_question = "What is Linear Regression and how does it predict outcomes?"
        default_ref = "Linear regression is a supervised learning algorithm that models the relationship between dependent and independent variables using a best-fit line to predict continuous outcomes by minimizing mean squared error."
        default_student = "Linear regression is a supervised learning algorithm that fits a best fit line to predict continuous outcomes by minimizing mean squared error."

    elif sample_choice == "Sample 3: Science (Water Drops - Full Marks)":
        default_question = "What causes the plain water drop on a flat surface to look like a dome?"
        default_ref = "Surface tension causes the plain water to look like a bead or dome."
        default_student = "The plain water looks like a dome because surface tension pulls the water droplets together into a bead."

    elif sample_choice == "Sample 4: Circular Question Rephrase (0 Marks)":
        default_question = "What causes the plain water drop on a flat surface to look like a dome?"
        default_ref = "Surface tension causes the plain water to look like a bead or dome."
        default_student = "The plain water looks like a dome because plain water is supposed to turn into a dome on flat surface."

    # Student Selection Dropdown (from DB)
    db = SessionLocal()
    try:
        registered_students = crud.get_students(db)
        student_options = {"Default Candidate (Auto-Assigned)": None}
        for s in registered_students:
            student_options[f"{s.name} (Roll: {s.roll_no})"] = s.id
    finally:
        db.close()

    selected_student_label = st.selectbox("👤 Select Student for Record:", list(student_options.keys()))
    selected_student_id = student_options[selected_student_label]

    # Question Bank Selector (Auto-fills Question & Model Answer)
    db_q = SessionLocal()
    try:
        bank_questions = crud.get_questions(db_q)
        q_options = {"Manual / Preset Input": None}
        for q in bank_questions:
            q_label = f"[{q.subject} - Q#{q.id}] {q.question_text[:65]}..."
            q_options[q_label] = q
    finally:
        db_q.close()

    st.subheader("❓ 1. Exam Question (Prompt)")
    
    # If questions exist in Question Bank, show dropdown
    if len(q_options) > 1:
        selected_q_label = st.selectbox(
            "📚 Select from Question Bank (Auto-fills Question & Model Answer):",
            list(q_options.keys()),
            help="Selecting a stored question will automatically populate the Question and Model Answer fields below."
        )
        selected_q_obj = q_options[selected_q_label]
        if selected_q_obj is not None:
            default_question = selected_q_obj.question_text
            default_ref = selected_q_obj.reference_answer

    question_input = st.text_input(
        "Enter or Edit Question:",
        value=default_question,
        placeholder="e.g. What is Linear Regression and how does it predict outcomes?"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📘 2. Reference (Model) Answer")
        ref_input = st.text_area(
            "Ideal marking scheme / model answer:",
            value=default_ref,
            height=140,
            placeholder="Type or paste the official model answer key..."
        )

    with col2:
        st.subheader("✍️ 3. Student Submitted Answer")
        student_input = st.text_area(
            "Student's written response:",
            value=default_student,
            height=140,
            placeholder="Type or paste the student's answer..."
        )

    grade_btn = st.button("🚀 Evaluate Answer & Generate GenAI Feedback", type="primary", use_container_width=True)

    if grade_btn:
        if not ref_input.strip():
            st.warning("⚠️ Please provide a Reference Model Answer.")
        elif not student_input.strip():
            st.error(f"❌ Student answer is blank! Total Marks: 0 / {max_marks}")
        else:
            with st.spinner("Evaluating answer, scoring rubric, generating GenAI feedback, and updating database..."):
                report = evaluate_answer(
                    student_answer=student_input,
                    reference_answer=ref_input,
                    question=question_input,
                    max_score=float(max_marks)
                )
                
                # Automatic Database Logging
                db_save = SessionLocal()
                saved_record_id = None
                saved_student_name = "Candidate"
                try:
                    if selected_student_id is not None:
                        active_student_id = selected_student_id
                        st_obj = crud.get_student_by_id(db_save, selected_student_id)
                        if st_obj:
                            saved_student_name = st_obj.name
                    else:
                        def_student = crud.create_student(
                            db_save,
                            name="General Candidate",
                            roll_no="CANDIDATE-DEFAULT",
                            email="candidate@evalai.edu"
                        )
                        active_student_id = def_student.id
                        saved_student_name = def_student.name

                    q_prompt = question_input.strip() if question_input.strip() else "Exam Question"
                    q_obj = crud.create_question(
                        db_save,
                        question_text=q_prompt,
                        reference_answer=ref_input.strip(),
                        max_marks=float(max_marks)
                    )

                    rec = crud.save_grading_record(
                        db=db_save,
                        student_id=active_student_id,
                        question_id=q_obj.id,
                        student_answer=student_input.strip(),
                        evaluation_result=report
                    )
                    saved_record_id = rec.id
                except Exception as e:
                    st.warning(f"Note: Database log status: {e}")
                finally:
                    db_save.close()
                
            st.session_state["latest_report"] = report
            st.session_state["saved_record_id"] = saved_record_id
            st.session_state["saved_student_name"] = saved_student_name

    # Render results
    if "latest_report" in st.session_state:
        report = st.session_state["latest_report"]
        st.divider()
        
        rec_id = st.session_state.get("saved_record_id")
        s_name = st.session_state.get("saved_student_name", "Student")
        if rec_id:
            st.success(f"💾 **Evaluation Automatically Recorded in Database!** (Record ID: `#{rec_id}` | Student: `{s_name}`)")
            
        # Metrics
        st.subheader("📊 1. Score & Rubric Breakdown")
        total_marks_val = report.get("total_marks", 0.0)
        norm_val = report.get("normalized_score", 0.0)
        raw = report.get("raw_scores", {})
        comps = report.get("components", {})
        errors = report.get("errors_detected", [])
        genai = report.get("genai_feedback", {})
        
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric(
                label=f"Total Marks Awarded (out of {max_marks})",
                value=f"{total_marks_val} / {max_marks}",
                delta=f"{round(norm_val * 100, 1)}% Score"
            )
        with m2:
            st.metric(label="Normalized Score", value=f"{norm_val} / 1.0")
        with m3:
            st.metric(label="Contradictions Detected", value=len(errors))
        with m4:
            st.metric(label="Factual Accuracy Rating", value=f"{round(raw.get('factual_accuracy', 0.0) * 100, 1)}%")
            
        st.progress(norm_val)
        
        # Rubric Table
        comp_data = []
        rubric_mapping = [
            ("Conceptual Correctness", "30%", raw.get("conceptual_correctness", 0.0), comps.get("Conceptual Correctness (30%)", 0.0)),
            ("Key Concept Coverage", "25%", raw.get("key_concept_coverage", 0.0), comps.get("Key Concept Coverage (25%)", 0.0)),
            ("Factual Accuracy", "20%", raw.get("factual_accuracy", 0.0), comps.get("Factual Accuracy (20%)", 0.0)),
            ("Relevance to Question", "10%", raw.get("relevance", 0.0), comps.get("Relevance (10%)", 0.0)),
            ("Explanation Quality", "10%", raw.get("explanation_quality", 0.0), comps.get("Explanation Quality (10%)", 0.0)),
            ("Completeness", "5%", raw.get("completeness", 0.0), comps.get("Completeness (5%)", 0.0)),
        ]
        
        for name, weight, raw_score_val, weighted_val in rubric_mapping:
            points = round(weighted_val * float(max_marks), 2)
            comp_data.append({
                "Evaluation Component": name,
                "Rubric Weight": weight,
                "Performance Rating": f"{round(raw_score_val * 100, 1)}%",
                "Points Awarded": f"{points} pts"
            })
            
        df_rubric = pd.DataFrame(comp_data)
        st.table(df_rubric)
        
        # GenAI Feedback Engine
        st.divider()
        st.subheader("🤖 2. GenAI Pedagogical Feedback Report")
        
        st.info(f"**{genai.get('personalized_summary', '')}**")
        
        fb_col1, fb_col2 = st.columns(2)
        with fb_col1:
            st.markdown("### ✅ Correct Concepts Identified")
            st.write(genai.get("correct_concepts", ""))

            # Only show errors section if there are actual errors/contradictions
            errors_detected = report.get("errors_detected", [])
            has_real_errors = any(
                "None of" not in e and "completely" not in e and "off-topic" not in e
                for e in errors_detected
            )
            if has_real_errors:
                st.markdown("### ❌ Conceptual Errors & Contradictions")
                st.write(genai.get("incorrect_statements", ""))

        with fb_col2:
            st.markdown("### 🔍 Missing Key Concepts")
            st.write(genai.get("missing_concepts", ""))
            
            st.markdown("### 💡 Step-by-Step Suggested Improvements")
            st.write(genai.get("suggested_improvements", ""))
            
        st.markdown("### 📖 Ideal Model Answer Key")
        st.code(genai.get("ideal_answer", ""), language="markdown")


# =================================================================
# TAB 2: Phase 3 Database & Interactive Data Editor
# =================================================================
with tab2:
    st.header("📚 Student Records & Evaluation History")
    
    # 1. Complete Grading Records Table with FULL QUESTION DISPLAY
    st.subheader("📋 Evaluation Records & History (With Full Exam Questions)")
    
    db = SessionLocal()
    try:
        records = crud.get_all_records(db, limit=100)
        if records:
            r_data = []
            for r in records:
                q_text_full = r.question.question_text if r.question else "N/A"
                r_data.append({
                    "Record #": r.id,
                    "Student Name": r.student.name if r.student else "N/A",
                    "Roll No": r.student.roll_no if r.student else "N/A",
                    "Exam Question": q_text_full,
                    "Student Answer": r.student_answer,
                    "Score Awarded": f"{r.total_marks} / {r.max_marks}",
                    "Grade %": f"{round(r.normalized_score * 100, 1)}%",
                    "Graded At": r.graded_at.strftime("%Y-%m-%d %H:%M:%S") if r.graded_at else ""
                })
            
            df_display = pd.DataFrame(r_data)
            st.dataframe(df_display, use_container_width=True)
            
            # Interactive Record Inspector
            with st.expander("🔍 Click to inspect complete report & GenAI feedback for a specific Record ID"):
                record_ids = [r.id for r in records]
                selected_rec_id = st.selectbox("Select Record ID to inspect:", record_ids)
                
                selected_rec = next((r for r in records if r.id == selected_rec_id), None)
                if selected_rec:
                    st.markdown(f"#### ❓ Exam Question (Record #{selected_rec.id}):")
                    st.info(selected_rec.question.question_text if selected_rec.question else "N/A")
                    
                    st.markdown("#### 📘 Reference Model Answer:")
                    st.write(selected_rec.question.reference_answer if selected_rec.question else "N/A")
                    
                    st.markdown("#### ✍️ Student Answer:")
                    st.write(selected_rec.student_answer)
                    
                    st.markdown(f"#### 🎯 Final Score: **{selected_rec.total_marks} / {selected_rec.max_marks}** ({round(selected_rec.normalized_score * 100, 1)}%)")
                    
                    if selected_rec.genai_feedback_json:
                        fb_obj = json.loads(selected_rec.genai_feedback_json)
                        st.markdown("#### 🤖 GenAI Summary:")
                        st.write(fb_obj.get("personalized_summary", ""))
                        st.markdown("#### 💡 Suggestions for Improvement:")
                        st.write(fb_obj.get("suggested_improvements", ""))
        else:
            st.info("No evaluation records logged in database yet. Grade an answer in Tab 1 to see it appear here!")
            
        st.divider()
        
        # 2. Interactive Editable Tables for Students & Questions
        st.subheader("✏️ Editable Database Tables (Click any cell to edit directly)")
        st.caption("Double-click any cell to edit names, roll numbers, or question details, then click 'Save Cell Edits' below the table.")
        
        dcol1, dcol2 = st.columns(2)
        
        # =========================================================
        # 2A: Registered Students (Editable Cells)
        # =========================================================
        with dcol1:
            st.markdown("### 👨‍🎓 Registered Students (Editable Grid)")
            students = crud.get_students(db)
            if students:
                s_data = [{"ID": s.id, "Student Name": s.name, "Roll No": s.roll_no, "Email": s.email or ""} for s in students]
                s_df = pd.DataFrame(s_data)
                
                edited_students = st.data_editor(
                    s_df,
                    disabled=["ID"],
                    use_container_width=True,
                    key="student_cell_editor"
                )
                
                if st.button("💾 Save Student Cell Edits", type="primary", key="save_student_btn"):
                    for _, row in edited_students.iterrows():
                        crud.update_student(
                            db,
                            student_id=int(row["ID"]),
                            name=str(row["Student Name"]).strip(),
                            roll_no=str(row["Roll No"]).strip(),
                            email=str(row["Email"]).strip()
                        )
                    st.success("✅ Student edits successfully saved to Database!")
                    st.rerun()
            else:
                st.info("No registered students found yet. Use the form below to register your first student!")
                
            # Quick Add Student Form
            with st.expander("➕ Register New Student"):
                with st.form("quick_student_form", clear_on_submit=True):
                    new_name = st.text_input("Full Name:")
                    new_roll = st.text_input("Roll Number:")
                    new_email = st.text_input("Email (Optional):")
                    if st.form_submit_button("Register Student", type="primary"):
                        if new_name and new_roll:
                            crud.create_student(db, new_name.strip(), new_roll.strip(), new_email.strip())
                            st.success(f"Registered {new_name}!")
                            st.rerun()
                            
        # =========================================================
        # 2B: Question Bank (Editable Cells)
        # =========================================================
        with dcol2:
            st.markdown("### 📝 Question Bank (Editable Grid)")
            questions = crud.get_questions(db)
            if questions:
                q_data = [{"ID": q.id, "Subject": q.subject, "Question Text": q.question_text, "Max Marks": float(q.max_marks)} for q in questions]
                q_df = pd.DataFrame(q_data)
                
                edited_questions = st.data_editor(
                    q_df,
                    disabled=["ID"],
                    use_container_width=True,
                    key="question_cell_editor"
                )
                
                if st.button("💾 Save Question Cell Edits", type="primary", key="save_question_btn"):
                    for _, row in edited_questions.iterrows():
                        crud.update_question(
                            db,
                            question_id=int(row["ID"]),
                            subject=str(row["Subject"]).strip(),
                            question_text=str(row["Question Text"]).strip(),
                            max_marks=float(row["Max Marks"])
                        )
                    st.success("✅ Question edits successfully saved to Database!")
                    st.rerun()
            else:
                st.info("No questions in bank yet. Use the form below to add one!")
                
            # Quick Add Question Form
            with st.expander("➕ Add New Question to Bank"):
                with st.form("quick_question_form", clear_on_submit=True):
                    q_subj = st.text_input("Subject:", value="General")
                    q_t = st.text_area("Question Text:")
                    q_r = st.text_area("Teacher Model Answer:")
                    q_m = st.number_input("Max Marks:", value=10.0, step=1.0)
                    if st.form_submit_button("Save Question", type="primary"):
                        if q_t and q_r:
                            crud.create_question(db, q_t.strip(), q_r.strip(), q_subj.strip(), float(q_m))
                            st.success("Question saved!")
                            st.rerun()

        # Database Management / Reset Tool
        st.divider()
        with st.expander("⚙️ Database Management (Reset / Wipe All Records)"):
            st.warning("⚠️ This will permanently delete all stored students, questions, and grading evaluation records.")
            if st.button("🗑️ Wipe All Database Records (Fresh Start)", type="secondary"):
                crud.clear_all_records(db)
                st.success("✅ All records successfully cleared from the database!")
                st.rerun()
    finally:
        db.close()
