"""Print the labels, relationships and property types of the graph, to check the templates against."""
from retrieval.templates import GraphRetriever

g = GraphRetriever("config.txt")
for query in ("CALL db.schema.nodeTypeProperties()", "CALL db.schema.relTypeProperties()",
              "MATCH (a)-[x]->(b) RETURN DISTINCT labels(a)[0] AS source, type(x) AS rel, labels(b)[0] AS target"):
    print("\n==", query)
    for row in g.run(query, {}):
        print(row)
g.close()
