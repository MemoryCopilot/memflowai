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

import logging
from time import time
from typing import Any, TYPE_CHECKING

from pydantic import BaseModel

from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.helpers import MAX_REFLEXION_ITERATIONS, semaphore_gather
from graphiti_core.llm_client import LLMClient
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode, create_entity_node_embeddings
from graphiti_core.prompts import prompt_library
from graphiti_core.prompts.dedupe_nodes import NodeDuplicate, NodeResolutions
from graphiti_core.prompts.extract_nodes import (
    EntitySummary,
    ExtractedEntities,
    ExtractedEntity,
    MissedEntities,
)
from graphiti_core.search.search import search
from graphiti_core.search.search_config import SearchResults
from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF, EDGE_HYBRID_SEARCH_RRF
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.utils.datetime_utils import utc_now

if TYPE_CHECKING:
    from graphiti_core.edges import EntityEdge

logger = logging.getLogger(__name__)


async def extract_nodes_reflexion(
    llm_client: LLMClient,
    episode: EpisodicNode,
    previous_episodes: list[EpisodicNode],
    node_names: list[str],
    ensure_ascii: bool = False,
) -> list[str]:
    # Prepare context for LLM
    context = {
        'episode_content': episode.content,
        'previous_episodes': [ep.content for ep in previous_episodes],
        'extracted_entities': node_names,
        'ensure_ascii': ensure_ascii,
    }

    llm_response = await llm_client.generate_response(
        prompt_library.extract_nodes.reflexion(context), MissedEntities
    )
    missed_entities = llm_response.get('missed_entities', [])

    return missed_entities


async def extract_nodes(
    clients: GraphitiClients,
    episode: EpisodicNode,
    previous_episodes: list[EpisodicNode],
    entity_types: dict[str, type[BaseModel]] | None = None,
    excluded_entity_types: list[str] | None = None,
) -> list[EntityNode]:
    start = time()
    llm_client = clients.llm_client
    llm_response = {}
    custom_prompt = ''
    entities_missed = True
    reflexion_iterations = 0

    entity_types_context = [
        {
            'entity_type_id': 0,
            'entity_type_name': 'Entity',
            'entity_type_description': 'Default entity classification. Use this entity type if the entity is not one of the other listed types.',
        }
    ]

    entity_types_context += (
        [
            {
                'entity_type_id': i + 1,
                'entity_type_name': type_name,
                'entity_type_description': type_model.__doc__,
            }
            for i, (type_name, type_model) in enumerate(entity_types.items())
        ]
        if entity_types is not None
        else []
    )

    context = {
        'episode_content': episode.content,
        'episode_timestamp': episode.valid_at.isoformat(),
        'previous_episodes': [ep.content for ep in previous_episodes],
        'custom_prompt': custom_prompt,
        'entity_types': entity_types_context,
        'source_description': episode.source_description,
        'ensure_ascii': clients.ensure_ascii,
    }

    while entities_missed and reflexion_iterations <= MAX_REFLEXION_ITERATIONS:
        if episode.source == EpisodeType.message:
            llm_response = await llm_client.generate_response(
                prompt_library.extract_nodes.extract_message(context),
                response_model=ExtractedEntities,
            )
        elif episode.source == EpisodeType.text:
            llm_response = await llm_client.generate_response(
                prompt_library.extract_nodes.extract_text(context), response_model=ExtractedEntities
            )
        elif episode.source == EpisodeType.json:
            llm_response = await llm_client.generate_response(
                prompt_library.extract_nodes.extract_json(context), response_model=ExtractedEntities
            )

        response_object = ExtractedEntities(**llm_response)

        extracted_entities: list[ExtractedEntity] = response_object.extracted_entities

        reflexion_iterations += 1
        if reflexion_iterations < MAX_REFLEXION_ITERATIONS:
            missing_entities = await extract_nodes_reflexion(
                llm_client,
                episode,
                previous_episodes,
                [entity.name for entity in extracted_entities],
                clients.ensure_ascii,
            )

            entities_missed = len(missing_entities) != 0

            custom_prompt = 'Make sure that the following entities are extracted: '
            for entity in missing_entities:
                custom_prompt += f'\n{entity},'

    filtered_extracted_entities = [entity for entity in extracted_entities if entity.name.strip()]
    end = time()
    logger.debug(f'Extracted new nodes: {filtered_extracted_entities} in {(end - start) * 1000} ms')
    # Convert the extracted data into EntityNode objects
    extracted_nodes = []
    for extracted_entity in filtered_extracted_entities:
        type_id = extracted_entity.entity_type_id
        if 0 <= type_id < len(entity_types_context):
            entity_type_name = entity_types_context[extracted_entity.entity_type_id].get(
                'entity_type_name'
            )
        else:
            entity_type_name = 'Entity'

        # Check if this entity type should be excluded
        if excluded_entity_types and entity_type_name in excluded_entity_types:
            logger.debug(f'Excluding entity "{extracted_entity.name}" of type "{entity_type_name}"')
            continue

        labels: list[str] = list({'Entity', str(entity_type_name)})

        new_node = EntityNode(
            name=extracted_entity.name,
            group_id=episode.group_id,
            labels=labels,
            summary='',
            created_at=utc_now(),
        )
        extracted_nodes.append(new_node)
        logger.debug(f'Created new node: {new_node.name} (UUID: {new_node.uuid})')

    logger.debug(f'Extracted nodes: {[(n.name, n.uuid) for n in extracted_nodes]}')
    return extracted_nodes


async def resolve_extracted_nodes(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    episode: EpisodicNode | None = None,
    previous_episodes: list[EpisodicNode] | None = None,
    entity_types: dict[str, type[BaseModel]] | None = None,
    existing_nodes_override: list[EntityNode] | None = None,
) -> tuple[list[EntityNode], dict[str, str], list[tuple[EntityNode, EntityNode]]]:
    llm_client = clients.llm_client
    driver = clients.driver

    search_results: list[SearchResults] = await semaphore_gather(
        *[
            search(
                clients=clients,
                query=node.name,
                group_ids=[node.group_id],
                search_filter=SearchFilters(),
                config=NODE_HYBRID_SEARCH_RRF,
            )
            for node in extracted_nodes
        ]
    )

    candidate_nodes: list[EntityNode] = (
        [node for result in search_results for node in result.nodes]
        if existing_nodes_override is None
        else existing_nodes_override
    )

    existing_nodes_dict: dict[str, EntityNode] = {node.uuid: node for node in candidate_nodes}

    existing_nodes: list[EntityNode] = list(existing_nodes_dict.values())

    existing_nodes_context = (
        [
            {
                **{
                    'idx': i,
                    'name': candidate.name,
                    'entity_types': candidate.labels,
                },
                **candidate.attributes,
            }
            for i, candidate in enumerate(existing_nodes)
        ],
    )

    entity_types_dict: dict[str, type[BaseModel]] = entity_types if entity_types is not None else {}

    # Prepare context for LLM
    extracted_nodes_context = [
        {
            'id': i,
            'name': node.name,
            'entity_type': node.labels,
            'entity_type_description': entity_types_dict.get(
                next((item for item in node.labels if item != 'Entity'), '')
            ).__doc__
            or 'Default Entity Type',
        }
        for i, node in enumerate(extracted_nodes)
    ]

    context = {
        'extracted_nodes': extracted_nodes_context,
        'existing_nodes': existing_nodes_context,
        'episode_content': episode.content if episode is not None else '',
        'previous_episodes': [ep.content for ep in previous_episodes]
        if previous_episodes is not None
        else [],
        'ensure_ascii': clients.ensure_ascii,
    }

    llm_response = await llm_client.generate_response(
        prompt_library.dedupe_nodes.nodes(context),
        response_model=NodeResolutions,
    )

    node_resolutions: list[NodeDuplicate] = NodeResolutions(**llm_response).entity_resolutions

    resolved_nodes: list[EntityNode] = []
    uuid_map: dict[str, str] = {}
    node_duplicates: list[tuple[EntityNode, EntityNode]] = []
    for resolution in node_resolutions:
        resolution_id: int = resolution.id
        duplicate_idx: int = resolution.duplicate_idx

        # Add boundary check for resolution_id
        if not (0 <= resolution_id < len(extracted_nodes)):
            logger.warning(
                f'Invalid resolution_id {resolution_id} (extracted_nodes length: {len(extracted_nodes)}). '
                f'Skipping this resolution. Resolution: {resolution}'
            )
            continue

        extracted_node = extracted_nodes[resolution_id]

        resolved_node = (
            existing_nodes[duplicate_idx]
            if 0 <= duplicate_idx < len(existing_nodes)
            else extracted_node
        )

        # resolved_node.name = resolution.get('name')

        resolved_nodes.append(resolved_node)
        uuid_map[extracted_node.uuid] = resolved_node.uuid

        duplicates: list[int] = resolution.duplicates
        if duplicate_idx not in duplicates and duplicate_idx > -1:
            duplicates.append(duplicate_idx)
        for idx in duplicates:
            existing_node = existing_nodes[idx] if idx < len(existing_nodes) else resolved_node

            node_duplicates.append((extracted_node, existing_node))

    logger.debug(f'Resolved nodes: {[(n.name, n.uuid) for n in resolved_nodes]}')

    # Import here to avoid circular dependency
    from graphiti_core.utils.maintenance.edge_operations import filter_existing_duplicate_of_edges
    
    new_node_duplicates: list[
        tuple[EntityNode, EntityNode]
    ] = await filter_existing_duplicate_of_edges(driver, node_duplicates)

    return resolved_nodes, uuid_map, new_node_duplicates


async def extract_attributes_from_nodes(
    clients: GraphitiClients,
    nodes: list[EntityNode],
    episode: EpisodicNode | None = None,
    previous_episodes: list[EpisodicNode] | None = None,
    entity_types: dict[str, type[BaseModel]] | None = None,
) -> list[EntityNode]:
    llm_client = clients.llm_client
    embedder = clients.embedder
    updated_nodes: list[EntityNode] = await semaphore_gather(
        *[
            extract_attributes_from_node(
                llm_client,
                node,
                episode,
                previous_episodes,
                entity_types.get(next((item for item in node.labels if item != 'Entity'), ''))
                if entity_types is not None
                else None,
                clients.ensure_ascii,
            )
            for node in nodes
        ]
    )

    await create_entity_node_embeddings(embedder, updated_nodes)

    return updated_nodes


async def extract_attributes_from_node(
    llm_client: LLMClient,
    node: EntityNode,
    episode: EpisodicNode | None = None,
    previous_episodes: list[EpisodicNode] | None = None,
    entity_type: type[BaseModel] | None = None,
    ensure_ascii: bool = False,
) -> EntityNode:
    node_context: dict[str, Any] = {
        'name': node.name,
        'summary': node.summary,
        'entity_types': node.labels,
        'attributes': node.attributes,
    }

    attributes_context: dict[str, Any] = {
        'node': node_context,
        'episode_content': episode.content if episode is not None else '',
        'previous_episodes': [ep.content for ep in previous_episodes]
        if previous_episodes is not None
        else [],
        'ensure_ascii': ensure_ascii,
    }

    summary_context: dict[str, Any] = {
        'node': node_context,
        'episode_content': episode.content if episode is not None else '',
        'previous_episodes': [ep.content for ep in previous_episodes]
        if previous_episodes is not None
        else [],
        'ensure_ascii': ensure_ascii,
    }

    llm_response = (
        (
            await llm_client.generate_response(
                prompt_library.extract_nodes.extract_attributes(attributes_context),
                response_model=entity_type,
                model_size=ModelSize.small,
            )
        )
        if entity_type is not None
        else {}
    )

    summary_response = await llm_client.generate_response(
        prompt_library.extract_nodes.extract_summary(summary_context),
        response_model=EntitySummary,
        model_size=ModelSize.small,
    )

    if entity_type is not None:
        entity_type(**llm_response)

    node.summary = summary_response.get('summary', '')
    node_attributes = {key: value for key, value in llm_response.items()}

    node.attributes.update(node_attributes)

    return node


async def get_connected_nodes_from_edges(
    driver,
    hydrated_nodes: list[EntityNode],
    lookup_nodes: list[EntityNode],
    entity_edges: list['EntityEdge'],
) -> dict[str, list[EntityNode]]:
    """
    Get nodes connected to hydrated_nodes based on entity_edges in memory.
    
    Args:
        driver: Graph driver for database queries
        hydrated_nodes: Nodes to find connections for
        lookup_nodes: All nodes to search within
        entity_edges: Edges to analyze for connections
        
    Returns:
        Dictionary mapping hydrated node UUIDs to lists of connected nodes
    """
    if not hydrated_nodes or not entity_edges:
        return {}

    hydrated_node_uuids = {node.uuid for node in hydrated_nodes}
    hydrated_node_lookup = {node.uuid: node for node in lookup_nodes}

    # Analyze edges to find connections
    connections: dict[str, set[str]] = {}

    for edge in entity_edges:
        source_uuid = edge.source_node_uuid
        target_uuid = edge.target_node_uuid

        # Check if one end is in hydrated_nodes
        if source_uuid in hydrated_node_uuids and target_uuid not in hydrated_node_uuids:
            if source_uuid not in connections:
                connections[source_uuid] = set()
            connections[source_uuid].add(target_uuid)
        elif target_uuid in hydrated_node_uuids and source_uuid not in hydrated_node_uuids:
            if target_uuid not in connections:
                connections[target_uuid] = set()
            connections[target_uuid].add(source_uuid)
        elif source_uuid in hydrated_node_uuids and target_uuid in hydrated_node_uuids:
            # Both nodes are in hydrated_nodes
            if source_uuid not in connections:
                connections[source_uuid] = set()
            if target_uuid not in connections:
                connections[target_uuid] = set()
            connections[source_uuid].add(target_uuid)
            connections[target_uuid].add(source_uuid)

    # Convert UUIDs to EntityNode objects
    result: dict[str, list[EntityNode]] = {}
    for hydrated_node_uuid, connected_uuids in connections.items():
        result[hydrated_node_uuid] = []
        for connected_uuid in connected_uuids:
            if connected_uuid in hydrated_node_lookup:
                result[hydrated_node_uuid].append(hydrated_node_lookup[connected_uuid])
                logger.debug(f"Found connected node {connected_uuid} in lookup")
            else:
                # Query database if not in lookup
                try:
                    connected_node = await EntityNode.get_by_uuid(driver, connected_uuid)
                    if connected_node:
                        result[hydrated_node_uuid].append(connected_node)
                        logger.debug(f"Found connected node {connected_uuid} in database")
                    else:
                        logger.warning(f"Connected node {connected_uuid} not found")
                except Exception as e:
                    logger.warning(f"Error retrieving connected node {connected_uuid}: {e}")

    return result


async def resolve_extracted_nodes_with_existing_edges(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    connected_nodes: dict[str, list[EntityNode]],
    extracted_edges: list['EntityEdge'] | None = None,
) -> tuple[list[EntityNode], list['EntityEdge']]:
    """
    Search for similar edges in existing knowledge graph and determine if
    newly extracted nodes are semantically redundant with existing edge content.
    
    Args:
        clients: GraphitiClients containing LLM, embedder, driver
        extracted_nodes: List of extracted nodes
        connected_nodes: Dictionary mapping node UUIDs to their connected nodes
        extracted_edges: Optional list of extracted edges
        
    Returns:
        Tuple of (filtered_nodes, updated_edges) after deduplication
    """
    driver = clients.driver
    logger.debug(f"Starting semantic redundancy analysis for {len(extracted_nodes)} extracted nodes")

    if extracted_edges is None:
        extracted_edges = []

    # Search for existing related edges for each node
    search_results: list[SearchResults] = await semaphore_gather(
        *[
            search(
                clients=clients,
                query=f"{node.name} {node.summary if node.summary else ''}".strip(),
                group_ids=[node.group_id],
                search_filter=SearchFilters(),
                config=EDGE_HYBRID_SEARCH_RRF,
            )
            for node in extracted_nodes
        ]
    )

    # Collect all searched existing edges
    existing_edges_dict: dict[str, EntityEdge] = {
        edge.uuid: edge for result in search_results for edge in result.edges
    }
    existing_edges: list[EntityEdge] = list(existing_edges_dict.values())

    logger.debug(f"Found {len(existing_edges)} existing edges through node search")

    if not existing_edges:
        logger.debug("No related edges found, no semantic deduplication needed")
        return extracted_nodes, extracted_edges

    # Import here to avoid circular dependency
    from graphiti_core.utils.maintenance.edge_operations import check_edge_node_semantic_similarity
    
    # Check for semantic redundancy
    removal_records = await check_edge_node_semantic_similarity(
        clients=clients,
        edges=existing_edges,
        nodes=extracted_nodes,
        connected_nodes=connected_nodes,
    )

    # Merge redundant nodes
    final_nodes, final_edges = await merge_extracted_nodes(
        removal_records=removal_records,
        extracted_nodes=extracted_nodes,
        extracted_edges=extracted_edges,
        clients=clients,
    )

    return final_nodes, final_edges


async def merge_extracted_nodes(
    removal_records: dict[str, Any],
    extracted_nodes: list[EntityNode],
    extracted_edges: list['EntityEdge'],
    clients: GraphitiClients,
) -> tuple[list[EntityNode], list['EntityEdge']]:
    """
    Merge redundant nodes identified by semantic analysis.
    
    Args:
        removal_records: Dictionary of redundant nodes and their target edges
        extracted_nodes: List of all extracted nodes
        extracted_edges: List of all extracted edges
        clients: GraphitiClients for embedder access
        
    Returns:
        Tuple of (final_nodes, final_edges) after merging
    """
    embedder = clients.embedder
    driver = clients.driver

    # Create lookup dictionary
    extracted_nodes_dict = {node.uuid: node for node in extracted_nodes}
    nodes_to_remove = set()
    nodes_b_to_update = []

    for node_key, record in removal_records.items():
        node_a_uuid = node_key
        redundant_edge = record.get('redundant_edge')
        common_connection = record.get('common_connection')

        # Get node_a from extracted_nodes
        node_a = extracted_nodes_dict.get(node_a_uuid)
        if not node_a:
            logger.warning(f"Node A (UUID: {node_a_uuid}) not found in extracted_nodes")
            continue

        if common_connection is None:
            logger.warning(f"No common connection found for node {node_a.name}, skipping merge")
            continue

        edge_source_uuid = redundant_edge.get('source_uuid')
        edge_target_uuid = redundant_edge.get('target_uuid')

        edge_connected_uuids = {edge_source_uuid, edge_target_uuid}
        common_connection_uuid = {common_connection.uuid}

        node_b_uuid_set = edge_connected_uuids - common_connection_uuid

        if len(node_b_uuid_set) != 1:
            logger.warning(f"Cannot determine unique node_b UUID for node_a {node_a_uuid}")
            continue

        node_b_uuid = list(node_b_uuid_set)[0]
        node_b = await EntityNode.get_by_uuid(driver, node_b_uuid)

        if not node_b:
            logger.warning(f"Node B (UUID: {node_b_uuid}) not found")
            continue

        # Merge node_a's summary into node_b
        logger.debug(f"Merging node_a ({node_a.name}) attributes into node_b ({node_b.name})")

        node_a_summary = node_a.summary
        node_b_summary = node_b.summary

        node_b.summary = f"{node_b_summary} {node_a_summary}".strip()

        # Regenerate summary embedding for node_b
        await node_b.generate_summary_embedding(embedder)

        # Update edges: replace node_a references with node_b
        logger.debug(f"Updating edges: replacing node_a UUID {node_a_uuid} with node_b UUID {node_b_uuid}")

        for edge in extracted_edges:
            if edge.source_node_uuid == node_a_uuid:
                edge.source_node_uuid = node_b_uuid
            if edge.target_node_uuid == node_a_uuid:
                edge.target_node_uuid = node_b_uuid

        # Mark node_a for removal
        nodes_to_remove.add(node_a_uuid)
        nodes_b_to_update.append(node_b)
        logger.debug(f"Successfully merged node_a ({node_a.name}) into node_b ({node_b.name})")

    # Remove marked nodes and add updated nodes
    final_nodes = [node for node in extracted_nodes if node.uuid not in nodes_to_remove]
    final_nodes.extend(nodes_b_to_update)

    if nodes_to_remove:
        logger.debug(f"Removed {len(nodes_to_remove)} redundant nodes after merging")

    return final_nodes, extracted_edges
