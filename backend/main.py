from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api import auth, upload, test_generation, evaluation, analytics, deletion

app = FastAPI(title="TESTIFY Backend API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(upload.router)
app.include_router(test_generation.router)
app.include_router(evaluation.router)
app.include_router(analytics.router)
app.include_router(deletion.router)

@app.get("/")
def read_root():
    return {"message": "Welcome to TESTIFY API"}
