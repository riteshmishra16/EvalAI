"""
EvalAI - Database CRUD Operations
Includes Add, Read, Update, and Delete operations for Students, Questions, and Records.
"""

import json
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from src.models_db import Student, ExamQuestion, GradingRecord


# =================================================================
# 1. Student Operations
# =================================================================
def create_student(db: Session, name: str, roll_no: str, email: Optional[str] = "") -> Student:
    """Registers a new student."""
    existing = db.query(Student).filter(Student.roll_no == roll_no).first()
    if existing:
        return existing
    student = Student(name=name, roll_no=roll_no, email=email)
    db.add(student)
    db.commit()
    db.refresh(student)
    return student


def get_students(db: Session, skip: int = 0, limit: int = 100) -> List[Student]:
    """Retrieves all registered students."""
    return db.query(Student).offset(skip).limit(limit).all()


def get_student_by_id(db: Session, student_id: int) -> Optional[Student]:
    """Retrieves a student by ID."""
    return db.query(Student).filter(Student.id == student_id).first()


def update_student(db: Session, student_id: int, name: str, roll_no: str, email: str) -> Optional[Student]:
    """Updates student information in the database."""
    student = db.query(Student).filter(Student.id == student_id).first()
    if student:
        student.name = name
        student.roll_no = roll_no
        student.email = email
        db.commit()
        db.refresh(student)
    return student


def delete_student(db: Session, student_id: int) -> bool:
    """Deletes a student and associated evaluations."""
    student = db.query(Student).filter(Student.id == student_id).first()
    if student:
        db.delete(student)
        db.commit()
        return True
    return False


# =================================================================
# 2. Exam Question Operations
# =================================================================
def create_question(
    db: Session,
    question_text: str,
    reference_answer: str,
    subject: str = "General",
    max_marks: float = 10.0
) -> ExamQuestion:
    """Adds a new question with teacher model answer to the database."""
    existing = db.query(ExamQuestion).filter(
        ExamQuestion.question_text == question_text,
        ExamQuestion.reference_answer == reference_answer
    ).first()
    if existing:
        return existing
        
    question = ExamQuestion(
        subject=subject,
        question_text=question_text,
        reference_answer=reference_answer,
        max_marks=max_marks
    )
    db.add(question)
    db.commit()
    db.refresh(question)
    return question


def get_questions(db: Session, skip: int = 0, limit: int = 100) -> List[ExamQuestion]:
    """Lists all stored exam questions."""
    return db.query(ExamQuestion).offset(skip).limit(limit).all()


def get_question_by_id(db: Session, question_id: int) -> Optional[ExamQuestion]:
    """Retrieves an exam question by ID."""
    return db.query(ExamQuestion).filter(ExamQuestion.id == question_id).first()


def update_question(
    db: Session,
    question_id: int,
    subject: str,
    question_text: str,
    max_marks: float,
    reference_answer: Optional[str] = None
) -> Optional[ExamQuestion]:
    """Updates an exam question in the database."""
    question = db.query(ExamQuestion).filter(ExamQuestion.id == question_id).first()
    if question:
        question.subject = subject
        question.question_text = question_text
        question.max_marks = max_marks
        if reference_answer:
            question.reference_answer = reference_answer
        db.commit()
        db.refresh(question)
    return question


def delete_question(db: Session, question_id: int) -> bool:
    """Deletes an exam question and its evaluation records."""
    question = db.query(ExamQuestion).filter(ExamQuestion.id == question_id).first()
    if question:
        db.delete(question)
        db.commit()
        return True
    return False


# =================================================================
# 3. Grading Records & History Operations
# =================================================================
def save_grading_record(
    db: Session,
    student_id: int,
    question_id: int,
    student_answer: str,
    evaluation_result: Dict[str, Any]
) -> GradingRecord:
    """Saves a complete grading evaluation and GenAI feedback into the database."""
    record = GradingRecord(
        student_id=student_id,
        question_id=question_id,
        student_answer=student_answer,
        total_marks=evaluation_result.get("total_marks", 0.0),
        max_marks=evaluation_result.get("max_marks", 10.0),
        normalized_score=evaluation_result.get("normalized_score", 0.0),
        components_json=json.dumps(evaluation_result.get("components", {})),
        matched_concepts_json=json.dumps(evaluation_result.get("matched_concepts", [])),
        missing_concepts_json=json.dumps(evaluation_result.get("missing_concepts", [])),
        errors_json=json.dumps(evaluation_result.get("errors_detected", [])),
        genai_feedback_json=json.dumps(evaluation_result.get("genai_feedback", {}))
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_all_records(db: Session, limit: int = 100) -> List[GradingRecord]:
    """Retrieves recent grading records across all students."""
    return db.query(GradingRecord).order_by(GradingRecord.graded_at.desc()).limit(limit).all()


def delete_grading_record(db: Session, record_id: int) -> bool:
    """Deletes an individual grading record."""
    record = db.query(GradingRecord).filter(GradingRecord.id == record_id).first()
    if record:
        db.delete(record)
        db.commit()
        return True
    return False


def get_student_history(db: Session, student_id: int) -> List[Dict[str, Any]]:
    """Retrieves full evaluation history for a student."""
    records = db.query(GradingRecord).filter(GradingRecord.student_id == student_id).all()
    history = []
    for r in records:
        history.append({
            "record_id": r.id,
            "question_id": r.question_id,
            "question_text": r.question.question_text if r.question else "",
            "student_answer": r.student_answer,
            "total_marks": r.total_marks,
            "max_marks": r.max_marks,
            "normalized_score": r.normalized_score,
            "graded_at": r.graded_at.strftime("%Y-%m-%d %H:%M:%S") if r.graded_at else "",
            "genai_summary": json.loads(r.genai_feedback_json).get("personalized_summary", "") if r.genai_feedback_json else ""
        })
    return history


def get_question_analytics(db: Session, question_id: int) -> Dict[str, Any]:
    """Calculates question performance metrics (average, highest, lowest score)."""
    records = db.query(GradingRecord).filter(GradingRecord.question_id == question_id).all()
    if not records:
        return {"total_submissions": 0, "average_marks": 0.0}
        
    scores = [r.total_marks for r in records]
    max_m = records[0].max_marks
    return {
        "question_id": question_id,
        "total_submissions": len(scores),
        "average_marks": round(sum(scores) / len(scores), 2),
        "max_marks": max_m,
        "highest_score": max(scores),
        "lowest_score": min(scores),
        "pass_rate_pct": round(len([s for s in scores if s >= 0.5 * max_m]) / len(scores) * 100, 1)
    }


def clear_all_records(db: Session):
    """Wipes all records, students, and questions for a clean slate."""
    db.query(GradingRecord).delete()
    db.query(Student).delete()
    db.query(ExamQuestion).delete()
    db.commit()
