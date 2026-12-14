from fastapi import APIRouter, HTTPException
from storage import read_students, write_student

router = APIRouter(
    prefix="/students",
    tags=["DELETE Students"]
)

@router.delete("/{students_id}")
def delete_student(student_id: int):
    students = read_students()
    for student in students:
        if student["id"] == student_id:
            students.remove(student)
            write_student(student)
            
            return {
                "message": "Student deleted successfully",
                "deleted_student": student
            }
    
    raise HTTPException(
        status_code=404,
        detail="Student not found"
    )