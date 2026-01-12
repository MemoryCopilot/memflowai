"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from typing import Any, Protocol, TypedDict

from pydantic import BaseModel, Field

from .models import Message, PromptFunction, PromptVersion
from .prompt_helpers import to_prompt_json


class EdgeDuplicate(BaseModel):
    duplicate_facts: list[int] = Field(
        ...,
        description='List of ids of any duplicate facts. If no duplicate facts are found, default to empty list.',
    )
    contradicted_facts: list[int] = Field(
        ...,
        description='List of ids of facts that should be invalidated. If no facts should be invalidated, the list should be empty.',
    )
    fact_type: str = Field(..., description='One of the provided fact types or DEFAULT')


class UniqueFact(BaseModel):
    uuid: str = Field(..., description='unique identifier of the fact')
    fact: str = Field(..., description='fact of a unique edge')


class UniqueFacts(BaseModel):
    unique_facts: list[UniqueFact]


class NodeEdgeRedundancyEvaluation(BaseModel):
    node_id: int = Field(..., description='ID of the node being evaluated')
    node_name: str = Field(..., description='Name of the node being evaluated')
    is_redundant: bool = Field(..., description='Whether the node is semantically redundant with any edge relationship')
    redundant_with_edge_id: int = Field(default=-1, description='ID of the edge that makes this node redundant, -1 if not redundant')
    reasoning: str = Field(..., description='Explanation for the redundancy decision')


class NodeEdgeRedundancyAnalysis(BaseModel):
    redundant_evaluations: list[NodeEdgeRedundancyEvaluation] = Field(..., description='List of node redundancy evaluations')


class Prompt(Protocol):
    edge: PromptVersion
    edge_list: PromptVersion
    resolve_edge: PromptVersion
    node_edge_redundancy: PromptVersion


class Versions(TypedDict):
    edge: PromptFunction
    edge_list: PromptFunction
    resolve_edge: PromptFunction
    node_edge_redundancy: PromptFunction


def edge(context: dict[str, Any]) -> list[Message]:
    return [
        Message(
            role='system',
            content='You are a helpful assistant that de-duplicates edges from edge lists.',
        ),
        Message(
            role='user',
            content=f"""
        Given the following context, determine whether the New Edge represents any of the edges in the list of Existing Edges.

        <EXISTING EDGES>
        {to_prompt_json(context['related_edges'], ensure_ascii=context.get('ensure_ascii', False), indent=2)}
        </EXISTING EDGES>

        <NEW EDGE>
        {to_prompt_json(context['extracted_edges'], ensure_ascii=context.get('ensure_ascii', False), indent=2)}
        </NEW EDGE>
        
        Task:
        If the New Edges represents the same factual information as any edge in Existing Edges, return the id of the duplicate fact
            as part of the list of duplicate_facts.
        If the NEW EDGE is not a duplicate of any of the EXISTING EDGES, return an empty list.

        Guidelines:
        1. The facts do not need to be completely identical to be duplicates, they just need to express the same information.
        """,
        ),
    ]


def edge_list(context: dict[str, Any]) -> list[Message]:
    return [
        Message(
            role='system',
            content='You are a helpful assistant that de-duplicates edges from edge lists.',
        ),
        Message(
            role='user',
            content=f"""
        Given the following context, find all of the duplicates in a list of facts:

        Facts:
        {to_prompt_json(context['edges'], ensure_ascii=context.get('ensure_ascii', False), indent=2)}

        Task:
        If any facts in Facts is a duplicate of another fact, return a new fact with one of their uuid's.

        Guidelines:
        1. identical or near identical facts are duplicates
        2. Facts are also duplicates if they are represented by similar sentences
        3. Facts will often discuss the same or similar relation between identical entities
        4. The final list should have only unique facts. If 3 facts are all duplicates of each other, only one of their
            facts should be in the response
        """,
        ),
    ]


def resolve_edge(context: dict[str, Any]) -> list[Message]:
    return [
        Message(
            role='system',
            content='You are a helpful assistant that de-duplicates facts from fact lists and determines which existing '
            'facts are contradicted by the new fact.',
        ),
        Message(
            role='user',
            content=f"""
        <NEW FACT>
        {context['new_edge']}
        </NEW FACT>
        
        <EXISTING FACTS>
        {context['existing_edges']}
        </EXISTING FACTS>
        <FACT INVALIDATION CANDIDATES>
        {context['edge_invalidation_candidates']}
        </FACT INVALIDATION CANDIDATES>
        
        <FACT TYPES>
        {context['edge_types']}
        </FACT TYPES>
        

        Task:
        If the NEW FACT represents identical factual information of one or more in EXISTING FACTS, return the idx of the duplicate facts.
        Facts with similar information that contain key differences should not be marked as duplicates.
        If the NEW FACT is not a duplicate of any of the EXISTING FACTS, return an empty list.
        
        Given the predefined FACT TYPES, determine if the NEW FACT should be classified as one of these types.
        Return the fact type as fact_type or DEFAULT if NEW FACT is not one of the FACT TYPES.
        
        Based on the provided FACT INVALIDATION CANDIDATES and NEW FACT, determine which existing facts the new fact contradicts.
        Return a list containing all idx's of the facts that are contradicted by the NEW FACT.
        If there are no contradicted facts, return an empty list.

        Guidelines:
        1. Some facts may be very similar but will have key differences, particularly around numeric values in the facts.
            Do not mark these facts as duplicates.
        """,
        ),
    ]


def node_edge_redundancy(context: dict[str, Any]) -> list[Message]:
    return [
        Message(
            role='system',
            content='You are an expert knowledge graph analyst specializing in identifying semantic redundancy between nodes and relationship edges.',
        ),
        Message(
            role='user',
            content=f"""
TASK: Analyze whether nodes are semantically redundant with existing relationship edges in the knowledge graph.

<NODES TO ANALYZE>
{to_prompt_json(context['nodes_context'], ensure_ascii=context.get('ensure_ascii', False), indent=2)}
</NODES TO ANALYZE>

<EXISTING RELATIONSHIP EDGES>
{to_prompt_json(context['edges_context'], ensure_ascii=context.get('ensure_ascii', False), indent=2)}
</EXISTING RELATIONSHIP EDGES>

OBJECTIVE:
Identify nodes whose semantic meaning is FULLY captured by an existing relationship edge's fact/description.
A node is redundant when:
1. The edge's fact description already conveys all the node's information
2. The node represents a restatement or abstract concept already expressed in the edge
3. Removing the node would NOT result in information loss

CRITICAL GUIDELINES - What to PRESERVE vs REMOVE:

ALWAYS PRESERVE (mark is_redundant=false):
- **Concrete Entities**: People, organizations, places, objects with specific names
  Examples: "John Smith", "Microsoft", "Tokyo", "Building 5", "Project Apollo"
  
- **Specific Values**: Numbers, dates, measurements, codes, identifiers
  Examples: "2024-01-15", "100kg", "$5000", "Document-2024-001"
  
- **Technical Terms**: Domain-specific terminology with precise meaning
  Examples: "API endpoint", "neural network", "database schema"
  
- **Actionable Entities**: Things that participate in multiple relationships
  Examples: "contract", "meeting", "transaction", "report"

EVALUATE FOR REMOVAL (may mark is_redundant=true):
- **Relationship Descriptors**: Generic labels that just describe the edge itself
  Examples: "relationship", "connection", "link", "association"
  
- **Abstract Categories**: Vague groupings without specific meaning
  Examples: "type", "kind", "category", "group" (without specific context)
  
- **Redundant Attributes**: Properties already captured in edge descriptions
  Examples: If edge says "John manages Sales team" → "manager role" node is redundant
  
- **Descriptive Concepts**: Labels that add no new factual information
  Examples: "status", "condition", "aspect" (when already described in edges)

ANALYSIS PROCESS:
For each node:
1. Check if it's a concrete entity with intrinsic value → PRESERVE
2. Check if all its information is in an edge's fact → Consider REMOVE
3. Verify the node doesn't participate in other relationships → Consider REMOVE
4. Ensure removal doesn't lose valuable information → Only then REMOVE

OUTPUT FORMAT:
- node_id: ID from nodes_context
- node_name: Name of the node
- is_redundant: true only if safe to remove, false otherwise (default to false when uncertain)
- redundant_with_edge_id: ID of the capturing edge (or -1)
- reasoning: Brief explanation of the decision

{context.get('analysis_instruction', '')}
        """,
        ),
    ]


versions: Versions = {'edge': edge, 'edge_list': edge_list, 'resolve_edge': resolve_edge, 'node_edge_redundancy': node_edge_redundancy}
