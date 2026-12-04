from dataprep_mcp.client.cli import Shell


async def _shell(hub):
    output: list[str] = []
    return Shell(hub, say=output.append, ask=lambda _: "n"), output


async def test_discovery_commands(make_hub):
    async with make_hub() as hub:
        shell, out = await _shell(hub)
        await shell.handle("servers")
        await shell.handle("tools dataprep")
        await shell.handle("prompts")
    text = "\n".join(out)
    assert "dataprep: DataPrep MCP" in text and "notes: notes" in text
    assert "[RA] dataprep_get_dashboard_data" in text   # read-only, app-only
    assert "[W ] dataprep_apply_preprocessing" in text  # changes something
    assert "notes_add_note" not in text                 # filtered to one server
    assert "dataprep: analyze_new_dataset(path)" in text


async def test_call_and_read(make_hub, messy_csv):
    async with make_hub() as hub:
        shell, out = await _shell(hub)
        await shell.handle(f'call dataprep_load_dataset {{"path": "{messy_csv.as_posix()}"}}')
        dataset_id = next(line for line in out if line.startswith("Loaded")).split(" as ")[1][:11]
        await shell.handle(f"read dataprep dataset://{dataset_id}/overview")
    text = "\n".join(out)
    assert "link: dataset://" in text and "(application/json)" in text


async def test_errors_are_reported_not_raised(make_hub):
    async with make_hub() as hub:
        shell, out = await _shell(hub)
        await shell.handle("call nope_tool {}")
        await shell.handle("read nowhere dataset://x")
        await shell.handle("frobnicate")
        assert await shell.handle("quit") is False
    text = "\n".join(out)
    assert "Error: " in text and "Unknown server" in text and "Unknown command" in text