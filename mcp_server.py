import asyncio
import os
import json
from dotenv import load_dotenv
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

load_dotenv()

# Initialize MCP server
app = Server("construction-safety-inspector")

@app.list_tools()
async def list_tools():
    return [
        Tool(
            name="inspect_photo",
            description="Analyze a construction site photo for safety hazards. Detects hazards, retrieves similar KOSHA cases, and generates a bilingual safety report.",
            inputSchema={
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Path to the construction site photo (JPG or PNG)"
                    }
                },
                "required": ["image_path"]
            }
        ),
        Tool(
            name="inspect_pdf",
            description="Analyze a construction incident report PDF. Extracts incident details, finds similar KOSHA cases, and generates an analysis report.",
            inputSchema={
                "type": "object",
                "properties": {
                    "pdf_path": {
                        "type": "string",
                        "description": "Path to the incident report PDF file"
                    }
                },
                "required": ["pdf_path"]
            }
        ),
        Tool(
            name="search_kosha_cases",
            description="Search the KOSHA accident database for similar past incidents using a text description.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Description of the hazard or accident to search for"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of similar cases to return (default 3)",
                        "default": 3
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="classify_hazard",
            description="Classify a hazard by type, severity, and applicable KOSHA regulation code.",
            inputSchema={
                "type": "object",
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "Description of the hazard"
                    },
                    "severity": {
                        "type": "string",
                        "description": "Severity level: HIGH, MEDIUM, or LOW"
                    }
                },
                "required": ["description", "severity"]
            }
        )
    ]

@app.call_tool()
async def call_tool(name: str, arguments: dict):
    from inspector import (
        inspect_photo as _inspect_photo,
        inspect_pdf as _inspect_pdf,
        hybrid_search,
        classify_hazard as _classify_hazard
    )

    if name == "inspect_photo":
        image_path = arguments["image_path"]
        if not os.path.exists(image_path):
            return [TextContent(type="text", text=f"Error: Image file not found at {image_path}")]
        
        result = _inspect_photo(image_path)
        if result:
            summary = f"""INSPECTION COMPLETE

Hazards Found: {len(result['hazards'])}
Overall Risk: {result['hazards'][0]['severity'] if result['hazards'] else 'NONE'}
Report Quality: {result['evaluation']['score']}/10
Annotated Image: {result['annotated_image']}

HAZARDS DETECTED:
"""
            for h in result['hazards']:
                summary += f"\n[{h['severity']}] {h['description_en']} (Confidence: {h['confidence']}%)"
            
            summary += f"\n\nFULL REPORT:\n{result['report'][:2000]}..."
            return [TextContent(type="text", text=summary)]
        else:
            return [TextContent(type="text", text="No hazards detected. Site appears safe.")]

    elif name == "inspect_pdf":
        pdf_path = arguments["pdf_path"]
        if not os.path.exists(pdf_path):
            return [TextContent(type="text", text=f"Error: PDF file not found at {pdf_path}")]
        
        result = _inspect_pdf(pdf_path)
        if result:
            summary = f"""PDF ANALYSIS COMPLETE

Accident Type: {result['incident_info'].get('accident_type', 'N/A')}
Korean Type: {result['incident_info'].get('accident_type_ko', 'N/A')}
Cause: {result['incident_info'].get('cause', 'N/A')}
Severity: {result['incident_info'].get('severity', 'N/A')}
Report Quality: {result['evaluation']['score']}/10

FULL REPORT:
{result['report'][:2000]}..."""
            return [TextContent(type="text", text=summary)]
        else:
            return [TextContent(type="text", text="Could not analyze PDF.")]

    elif name == "search_kosha_cases":
        query = arguments["query"]
        top_k = arguments.get("top_k", 3)
        cases = hybrid_search(query, top_k=top_k)
        
        result = f"Found {len(cases)} similar KOSHA cases for: '{query}'\n\n"
        for i, case in enumerate(cases):
            result += f"Case {i+1} (Source: {case['source']}):\n"
            result += f"{case['text'][:300]}...\n\n"
        
        return [TextContent(type="text", text=result)]

    elif name == "classify_hazard":
        description = arguments["description"]
        severity = arguments["severity"]
        result = _classify_hazard(description, severity)
        
        output = f"""HAZARD CLASSIFICATION

Type: {result['hazard_type']}
Severity: {result['severity']}
Regulation: {result['regulation']}
Immediate Action Required: {result['immediate_action_required']}"""
        
        return [TextContent(type="text", text=output)]

    else:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]

async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())

if __name__ == "__main__":
    print("Starting Construction Safety Inspector MCP Server...")
    asyncio.run(main())