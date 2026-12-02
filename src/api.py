"""
EvalAI - FastAPI Backend Service (Phase 3: MySQL / Database Parity)
Run via:
  uvicorn src.api:app --reload --port 8000
Interactive API Docs:
  http://127.0.0.1:8000/docs
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database import get_db, init_db
from src.predict import evaluate_answer, get_model_and_vectorizer
from src import crud

app = FastAPI(
    title="EvalAI - Short Answer Grading & Database API",
    description="Full Backend API with MySQL storage, Student Records, Rubrics, and GenAI Feedback.",
    version="3.0.0"
)

# Auto-initialize database tables
init_db()


# =================================================================
# Pydantic Schemas
# =================================================================
class StudentCreate(BaseModel):
    name: str = Field(..., example="Rahul Sharma")
    roll_no: str = Field(..., example="CS-2026-042")
    email: Optional[str] = Field(default="", example="rahul@evalai.edu")


class QuestionCreate(BaseModel):
    subject: str = Field(default="Machine Learning", example="Machine Learning")
    question_text: str = Field(..., example="What is Linear Regression and how does it predict outcomes?")
    reference_answer: str = Field(..., example="Linear regression is a supervised learning algorithm that models relationship between variables using a best-fit line to predict continuous outcomes by minimizing mean squared error.")
    max_marks: float = Field(default=10.0, example=10.0)


class GradeSubmissionRequest(BaseModel):
    student_id: int = Field(..., example=1)
    question_id: int = Field(..., example=1)
    student_answer: str = Field(..., example="Linear regression is a supervised learning algorithm that fits a best-fit line to predict continuous variables.")


class AdHocEvaluationRequest(BaseModel):
    question: Optional[str] = Field(default="", example="What is Linear Regression?")
    student_answer: str = Field(..., example="Linear regression is a supervised learning algorithm.")
    reference_answer: str = Field(..., example="Linear regression is a supervised learning algorithm that predicts continuous values.")
    max_score: Optional[float] = Field(default=10.0, example=10.0)


# =================================================================
# 1. System Health
# =================================================================
@app.get("/")
def home():
    """API health check & model status."""
    _, _, model_name = get_model_and_vectorizer()
    return {
        "project": "EvalAI",
        "phase": "Phase 3 (FastAPI + Database Storage)",
        "status": "Online",
        "active_model": model_name,
        "docs_url": "/docs"
    }


# =================================================================
# 2. Student Management Endpoints
# =================================================================
@app.post("/students", status_code=201)
def register_student(req: StudentCreate, db: Session = Depends(get_db)):
    """Registers a new student."""
    student = crud.create_student(db, name=req.name, roll_no=req.roll_no, email=req.email)
    return {
        "status": "success",
        "student_id": student.id,
        "name": student.name,
        "roll_no": student.roll_no,
        "email": student.email
    }


@app.get("/students")
def list_students(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    """Retrieves list of registered students."""
    students = crud.get_students(db, skip=skip, limit=limit)
    return [
        {"id": s.id, "name": s.name, "roll_no": s.roll_no, "email": s.email}
        for s in students
    ]


# =================================================================
# 3. Exam Question Management Endpoints
# =================================================================
@app.post("/questions", status_code=201)
def create_exam_question(req: QuestionCreate, db: Session = Depends(get_db)):
    """Creates a new exam question with teacher model answer."""
    q = crud.create_question(
        db,
        question_text=req.question_text,
        reference_answer=req.reference_answer,
        subject=req.subject,
        max_marks=req.max_marks
    )
    return {
        "status": "success",
        "question_id": q.id,
        "subject": q.subject,
        "question_text": q.question_text,
        "max_marks": q.max_marks
    }


@app.get("/questions")
def list_exam_questions(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    """Lists all stored exam questions."""
    questions = crud.get_questions(db, skip=skip, limit=limit)
    return [
        {
            "id": q.id,
            "subject": q.subject,
            "question_text": q.question_text,
            "reference_answer": q.reference_answer,
            "max_marks": q.max_marks
        }
        for q in questions
    ]


# =================================================================
# 4. Grading & Evaluation Endpoints (With DB Persistence)
# =================================================================
@app.post("/grade")
def grade_and_store_submission(req: GradeSubmissionRequest, db: Session = Depends(get_db)):
    """
    Evaluates a student's answer for a specific question,
    stores the full record in MySQL/DB, and returns the grading report.
    """
    student = crud.get_student_by_id(db, req.student_id)
    if not student:
        raise HTTPException(status_code=404, detail=f"Student ID {req.student_id} not found.")
        
    question = crud.get_question_by_id(db, req.question_id)
    if not question:
        raise HTTPException(status_code=404, detail=f"Question ID {req.question_id} not found.")
        
    # Run Complete Evaluation & GenAI Feedback Pipeline
    result = evaluate_answer(
        student_answer=req.student_answer,
        reference_answer=question.reference_answer,
        question=question.question_text,
        max_score=question.max_marks
    )
    
    # Save record to Database
    record = crud.save_grading_record(
        db=db,
        student_id=student.id,
        question_id=question.id,
        student_answer=req.student_answer,
        evaluation_result=result
    )
    
    return {
        "status": "success",
        "record_id": record.id,
        "student_name": student.name,
        "roll_no": student.roll_no,
        "subject": question.subject,
        "total_marks": record.total_marks,
        "max_marks": record.max_marks,
        "normalized_score": record.normalized_score,
        "components": result.get("components", {}),
        "errors_detected": result.get("errors_detected", []),
        "matched_concepts": result.get("matched_concepts", []),
        "missing_concepts": result.get("missing_concepts", []),
        "genai_feedback": result.get("genai_feedback", {})
    }


@app.get("/students/{student_id}/report")
def get_student_report_card(student_id: int, db: Session = Depends(get_db)):
    """Retrieves full evaluation history and report card for a student."""
    student = crud.get_student_by_id(db, student_id)
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
        
    history = crud.get_student_history(db, student_id)
    return {
        "student_id": student.id,
        "name": student.name,
        "roll_no": student.roll_no,
        "total_evaluations": len(history),
        "history": history
    }


@app.get("/questions/{question_id}/analytics")
def get_question_stats(question_id: int, db: Session = Depends(get_db)):
    """Retrieves analytics and score distribution for an exam question."""
    q = crud.get_question_by_id(db, question_id)
    if not q:
        raise HTTPException(status_code=404, detail="Question not found")
        
    analytics = crud.get_question_analytics(db, question_id)
    return {
        "question_text": q.question_text,
        "subject": q.subject,
        **analytics
    }


# Ad-hoc evaluation without database requirements
@app.post("/evaluate")
def evaluate_adhoc(req: AdHocEvaluationRequest):
    """Ad-hoc evaluator without saving to database."""
    return evaluate_answer(
        student_answer=req.student_answer,
        reference_answer=req.reference_answer,
        question=req.question,
        max_score=req.max_score
    )
