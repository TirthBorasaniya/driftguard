"""Alembic environment; `migrate` passes the open connection."""

from alembic import context

from driftguard.decisions.tables import metadata

context.configure(
    connection=context.config.attributes["connection"],
    target_metadata=metadata,
    version_table="decision_log_version",
)
with context.begin_transaction():
    context.run_migrations()
