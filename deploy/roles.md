# User roles

Users have a `role` of either `trainee` (default) or `instructor`.

- **trainee** — sees and manages only their own sessions.
- **instructor** — additionally gets read access to every user's sessions,
  results, and artifacts, plus the instructor-only endpoints:
  `GET /users`, `GET /sessions?user_id=...`, `GET /trends/history?user_id=...`,
  and `GET /trends/cohort`.

Mutating session actions (stop, grade, re-export, retry, regenerate, delete)
remain owner-only regardless of role.

## Changing a role

New accounts register as `trainee`. Promote (or demote) a user with the
`set_role` CLI inside the running API container:

```bash
docker compose exec api python -m app.set_role <username> instructor
docker compose exec api python -m app.set_role <username> trainee
```

The change takes effect on the user's next API request; no restart needed.
