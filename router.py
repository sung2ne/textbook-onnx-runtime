current_session = session_a
current_version = "v1"


@app.post("/admin/rollback")
async def rollback():
    global current_session, current_version
    current_session = session_a
    current_version = "v1"
    return {"status": "롤백 완료", "version": current_version}
