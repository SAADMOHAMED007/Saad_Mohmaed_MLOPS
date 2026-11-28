
import hashlib
import hmac
import json
import os
import subprocess

from fastapi import FastAPI, Header, HTTPException, Request

app = FastAPI(title="GitHub to Prefect Webhook")

PROJECT_DIR = r"C:\Users\MSI\ml_project"
DEPLOYMENT_NAME = "all/ml-pipeline-all"


@app.post("/github-webhook")
async def github_webhook(
    request: Request,
    x_github_event: str = Header(default=""),
    x_hub_signature_256: str = Header(default=""),
):
    # 1. Verify webhook secret
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET")

    if not secret:
        raise HTTPException(
            status_code=500,
            detail="Missing webhook secret"
        )

    # 2. Read GitHub request body
    body = await request.body()

    expected = "sha256=" + hmac.new(
        secret.encode(),
        body,
        hashlib.sha256
    ).hexdigest()

    # 3. Verify GitHub signature
    if not hmac.compare_digest(expected, x_hub_signature_256):
        raise HTTPException(
            status_code=401,
            detail="Invalid signature"
        )

    # 4. Ignore events other than push
    if x_github_event != "push":
        return {"message": "Event ignored"}

    # 5. Read GitHub payload
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail="Invalid JSON payload"
        )

    # 6. Only process pushes to main
    if payload.get("ref") != "refs/heads/main":
        return {"message": "Not main branch"}

    # 7. Configure Prefect environment
    env = os.environ.copy()
    env["PREFECT_API_URL"] = "http://127.0.0.1:4200/api"

    prefect_exe = os.path.join(
        PROJECT_DIR,
        "venv",
        "Scripts",
        "prefect.exe"
    )

    # 8. Trigger Prefect deployment
    print("WEBHOOK: Push received on main")
    print("PREFECT EXECUTABLE:", prefect_exe)
    print("PREFECT API:", env["PREFECT_API_URL"])

    try:
        result = subprocess.run(
            [
                prefect_exe,
                "deployment",
                "run",
                DEPLOYMENT_NAME
            ],
            cwd=PROJECT_DIR,
            env=env,
            capture_output=True,
            text=True,
            timeout=60
        )

    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=504,
            detail="Prefect command timed out"
        )

    except OSError as error:
        print("PREFECT EXECUTION ERROR:", str(error))
        raise HTTPException(
            status_code=500,
            detail="Could not execute Prefect command"
        )

    # 9. Check Prefect execution result
    if result.returncode != 0:
        print("PREFECT RETURN CODE:", result.returncode)
        print("PREFECT STDOUT:", result.stdout)
        print("PREFECT STDERR:", result.stderr)

        raise HTTPException(
            status_code=500,
            detail={
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode
            }
        )

    # 10. Return success
    print("PREFECT SUCCESS:", result.stdout)

    return {
        "message": "Prefect pipeline triggered successfully",
        "deployment": DEPLOYMENT_NAME,
        "output": result.stdout
    }


@app.get("/")
def home():
    return {
        "message": "GitHub to Prefect webhook is running"
    }
