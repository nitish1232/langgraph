def get_graph(graph):
    mermaid_code = graph.get_graph().draw_mermaid()
    html = f"""
            <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
            <div class="mermaid">
            {mermaid_code}
            </div>
            <script>mermaid.initialize({{ startOnLoad: true }});</script>
            """
    return html
