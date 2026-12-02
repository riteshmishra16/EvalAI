"""
EvalAI - Database ORM Models
Tables:
  1. students
  2. exam_questions
  3. grading_records
"""

from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from src.database import Base


class Student(Base):
    __tablename__ = "students"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    roll_no = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(150), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    evaluations = relationship("GradingRecord", back_populates="student", cascade="all, delete-orphan")


class ExamQuestion(Base):
    __tablename__ = "exam_questions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    subject = Column(String(100), nullable=False, default="General")
    question_text = Column(Text, nullable=False)
    reference_answer = Column(Text, nullable=False)
    max_marks = Column(Float, default=10.0)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    evaluations = relationship("GradingRecord", back_populates="question", cascade="all, delete-orphan")


class GradingRecord(Base):
    __tablename__ = "grading_records"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    student_id = Column(Integer, ForeignKey("students.id"), nullable=False)
    question_id = Column(Integer, ForeignKey("exam_questions.id"), nullable=False)
    
    student_answer = Column(Text, nullable=False)
    total_marks = Column(Float, nullable=False)
    max_marks = Column(Float, nullable=False)
    normalized_score = Column(Float, nullable=False)
    
    # JSON-encoded technical and feedback reports
    components_json = Column(Text, nullable=True)
    matched_concepts_json = Column(Text, nullable=True)
    missing_concepts_json = Column(Text, nullable=True)
    errors_json = Column(Text, nullable=True)
    genai_feedback_json = Column(Text, nullable=True)
    
    graded_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    student = relationship("Student", back_populates="evaluations")
    question = relationship("ExamQuestion", back_populates="evaluations")
