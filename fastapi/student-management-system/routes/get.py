from fastapi import APIRouter, HTTPException, Query
from typing import Literal
import math 
from storage import read_students

router = APIRouter(
    prefix="/students",
    tags=["GET Students"]
)


# GET All students
@router.get("/")
def get_all_students():
    students = read_students()
    return {
        "total": len(students),
        "students": students
    }
    
# Filter students
@router.get("/filter")
def filter_students(
    city: str | None = None,
    department: str | None = None,
    gender: str | None = None, 
    min_age: int | None = Query(default=None, ge=1),
    max_age: int | None = Query(default= None, ge=1),
    min_gpa: float | None = Query (default=None, ge=0, le=4),
    max_gpa: float | None = Query (default=None, ge=0, le=4)
):
    students = read_students()
    
    if min_age is not None and max_age is not None:
        if min_age > max_age:
            raise HTTPException(
                status_code = 400, 
                detail =  "Minmimum age can not exceed maximum age"
            )
            
    if min_gpa is not None and max_gpa is not None:
        if min_gpa > max_gpa:
            raise HTTPException(
                status_code=400,
                detail = "Minium gpa can not exceed maximum gpa"
            )
                 
    results = []
    
    for student in students: 
        if city and student["city"].lower() != city.lower():
            continue  
        if department and student["department"].lower() != department.lower():
            continue 
        if gender and student["gender"].lower() != gender.loweer():
            continue  
        if min_age is not None and student["age"] < min_age:
            continue 
        if max_age is not None and student["age"] > max_age:
            continue
        if min_gpa is not None and student["gpa"] < min_gpa:
            continue
        if max_gpa is not None and student["gpa"] > max_gpa:
            continue 
        
        results.append(students)
        
    return {
        "Total Students": len(results),
        "Filtered Students": results
    }


# Search Students 
@router.get("/search")
def search_studnets(q: str = Query(min_length=1)):
    students = read_students()
    results = [
        student for student in students 
        if q.lower() in student["name"].lower()
        or q.lower() in student["email"]. lower()
    ]
    return {
        "query": q,
        "total": len(results),
        "students": results
    }
    
    
# Pagination
@router.get("/paginate")
def paginate_studnets(
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=5, ge=1, le=100)
):
    students = read_students()
    total = len(students)
    total_pages = math.ceil(total / limit)
    start = (page - 1) * limit 
    end = start + limit 
    results = students[start:end]
    
    return {
        "total_students": total,
        "total_pages": total_pages,
        "current_page": page,
        "per_page": limit,
        "students_on_page": len(results),
        "Students": results
    }
    
    
# Sort Students 
@router.get("/sort")
def sort_students(
    sort_by: Literal [
        "name",
        "age",
        "gpa",
        "enrollment_year",
    ] = "name", 
    
    order: Literal ["asc", "desc"] = "asc"
):
    students = read_students()
    
    results = sorted (
        students,
        key = lambda student: student [sort_by],
        reversae= (order == "desc")
    )
    return {
        "sort_by": sort_by,
        "order": order,
        "total": len(results),
        "students": results 
         }
    
    
# Get Student by ID
@router.get("/{student_id}")
def get_student_by_id(student_id: int):
    students = read_students()
    
    for student in students:
        if student["id"] == student_id:
            return student
        
    raise HTTPException(
        status_code = 404, 
        detail= "Student Not Found"
    )