from fastapi import APIRouter, HTTPException
from models import StudentCreate, StudentUpdate
from storage import read_students, write_student

router = APIRouter(
    prefix="/students",
    tags=["UPDATE Students"]
)

@router.put("/{student_id}")
def update_student(
    student_id: int,
    updated_studdent: StudentCreate
):
    students = read_students()
    
    for index, student in enumerate(students):
        if student["id"] == student_id:
            
            for existing in students:
                if (
                    existing["id"] !=student_id
                    and existing["email"].lower() == 
                    str(updated_studdent.email).lower()
                ):
                    raise HTTPException(
                        status_code=409,
                        detail="Email Already belongs to someone else"
                    )
            
            updated_data = updated_studdent.model_dump(mode="json")
            updated_data["id"] = student_id
            students[index] = updated_data
            write_student(students)
            return {
                "message":"Student updated successfully",
                "Student": updated_data
            }
            
        raise HTTPException(
            status_code=404,
            detail="Student not found"
        )
        
    
@router.patch("/{student_id}")
def partial_update_Student(
    student_id: int,
    updated_data: StudentUpdate
):
    students = read_students()
    
    for student in students:
        if student["id"] == student_id:
            changes = updated_data.model_dump(
                exclude_unset=True,
                exclude_none=True,
                mode="json"
            )
            
            if not changes:
                raise HTTPException(
                    status_code=400,
                    detail="No update data is provided"
                )
                
            if "email" in changes:
                for existing in students:
                    if (
                        existing["id"] != student_id
                        and existing["email"].lower() == changes["email"].lower()
                    ):
                        raise HTTPException(
                            status_code=409,
                            detail="Email already belongs to another student"
                        )
                        
            student.update(changes)
            write_student(students)
            return {
                "message": "Student Partially updated successfully",
                "student": student
            }
            
        raise HTTPException(
            status_code = 404,
            detail="Student not found"
        )