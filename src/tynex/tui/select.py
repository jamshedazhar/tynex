"""Arrow-key list selector shared by the interactive TUI and the CLI login flow."""

from typing import Any


def select_option(
    title: str, options: list[str], *, input: Any = None, output: Any = None, selected: int = 0
) -> int | None:
    """Arrow-key list selector with type-to-filter."""
    from prompt_toolkit.application import Application
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.keys import Keys
    from prompt_toolkit.layout import Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.styles import Style

    if not options:
        return None
    state = {"position": min(max(selected, 0), len(options) - 1), "query": ""}

    def matches() -> list[int]:
        query = state["query"].casefold()
        return [index for index, option in enumerate(options) if query in option.casefold()]

    def render() -> FormattedText:
        found = matches()
        state["position"] = min(state["position"], max(len(found) - 1, 0))
        fragments: list[tuple[str, str]] = [
            ("class:title", f"{title}\n"),
            ("class:hint", f"  filter: {state['query'] or '(type to search)'}\n"),
        ]
        for position, index in enumerate(found):
            is_selected = position == state["position"]
            marker = "❯ " if is_selected else "  "  # noqa: RUF001 — intentional prompt glyph
            fragments.append(("class:selected" if is_selected else "", f"{marker}{options[index]}\n"))
        if not found:
            fragments.append(("class:hint", "  no matches\n"))
        fragments.append(("class:hint", "(↑/↓ to move, type to filter, Enter to select, Esc to cancel)"))
        return FormattedText(fragments)

    keys = KeyBindings()

    @keys.add("up")
    @keys.add("k", filter=Condition(lambda: not state["query"]))
    def _move_up(event: Any) -> None:
        del event
        found = matches()
        if found:
            state["position"] = (state["position"] - 1) % len(found)

    @keys.add("down")
    @keys.add("j", filter=Condition(lambda: not state["query"]))
    def _move_down(event: Any) -> None:
        del event
        found = matches()
        if found:
            state["position"] = (state["position"] + 1) % len(found)

    @keys.add("enter")
    def _accept(event: Any) -> None:
        found = matches()
        if found:
            event.app.exit(result=found[min(state["position"], len(found) - 1)])

    @keys.add("backspace")
    def _backspace(event: Any) -> None:
        del event
        state["query"] = state["query"][:-1]
        state["position"] = 0

    @keys.add(Keys.Any)
    def _type(event: Any) -> None:
        if event.data and event.data.isprintable():
            state["query"] += event.data
            state["position"] = 0

    @keys.add("escape")
    @keys.add("c-c")
    def _cancel(event: Any) -> None:
        event.app.exit(result=None)

    style = Style.from_dict({"title": "bold", "selected": "ansicyan bold", "hint": "italic #888888"})
    app: Application[int | None] = Application(
        layout=Layout(Window(FormattedTextControl(render), dont_extend_height=True)),
        key_bindings=keys,
        style=style,
        input=input,
        output=output,
    )
    return app.run()
