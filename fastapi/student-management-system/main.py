from fastapi import FastAPI
from routes import get, post, update, delete 

app = FastAPI(
    title="Student Management API",
    description = "Student CRUD API using FastAPI and JSON storage",
    version="1.0.0"
)

app.include_router(get.router)
app.include_router(post.router)
app.include_router(update.router)
app.include_router(delete.router)

@app.get("/")
def root():
    return{
        "message": "Welcome to student Management API"
    }