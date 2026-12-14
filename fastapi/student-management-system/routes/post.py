from fastapi import APIRouter, HTTPException, status 
from models import StudentCreate
from storage import read_students, write_student

router = APIRouter(
    prefix="/students",
    tags=["POST Students"]
)

@router.post("/", status_code=status.HTTP_201_CREATED)
def create_student(student: StudentCreate):
    
    students = read_students()
    
    for existing in students:
        if existing["email"].lower() == str (student.email).lower():
            raise HTTPException(
                status_code = 409,
                detail="Email Already exists"
            )
            
        new_id = max(
            (s["id"] for s in students),
            default = 0
        ) + 1
        
        new_student = student.model_dump(mode="json")
        new_student["id"] = new_id
        students.append(new_student)
        write_student(students)
        
        return {
            "message": "Student Created Successfully",
            "student": new_student
        }