from typing import Optional, Tuple, List
import logging
from pathlib import Path
from shinka.database import Program
from shinka.llm import LLMClient
from shinka.prompts import (
    NOVELTY_SYSTEM_MSG,
    NOVELTY_USER_MSG,
    NOVELTY_MULTI_USER_MSG,
)

logger = logging.getLogger(__name__)


class NoveltyJudge:
    """Handles novelty assessment for generated code using LLM-based comparison."""

    def __init__(
        self,
        novelty_llm_client: Optional[LLMClient] = None,
        language: str = "python",
        similarity_threshold: float = 1.0,
        max_novelty_attempts: int = 3,
    ):
        self.novelty_llm_client = novelty_llm_client
        self.language = language
        self.similarity_threshold = similarity_threshold
        self.max_novelty_attempts = max_novelty_attempts

    def should_check_novelty(
        self,
        code_embedding: List[float],
        generation: int,
        parent_program: Optional[Program],
        database,
    ) -> bool:
        """
        Check if novelty assessment should be performed.

        Args:
            code_embedding: Embedding vector of the proposed code
            generation: Current generation number
            parent_program: Parent program
            database: Database instance for similarity computation

        Returns:
            Boolean indicating if novelty check should be performed
        """
        if generation == 0 or not parent_program:
            return False

        # LLM-only fallback: no embedding but a novelty LLM is configured.
        # We'll compare against parent (+ real siblings) instead of embedding similarity.
        if not code_embedding:
            return self.novelty_llm_client is not None

        # Embedding-based path: require island information and initialization
        if (
            parent_program.island_idx is not None
            and hasattr(database, "island_manager")
            and database.island_manager is not None
            and hasattr(database.island_manager, "are_all_islands_initialized")
            and database.island_manager.are_all_islands_initialized()
        ):
            return True

        return False

    def assess_novelty_with_rejection_sampling(
        self,
        exec_fname: str,
        code_embedding: List[float],
        parent_program: Program,
        database,
    ) -> Tuple[bool, dict]:
        """
        Perform novelty assessment with rejection sampling.

        Args:
            exec_fname: Path to the executable file containing the code
            code_embedding: Embedding vector of the proposed code
            parent_program: Parent program for island-based similarity
            database: Database instance for similarity computation

        Returns:
            Tuple of (should_accept, novelty_metadata)
        """
        novelty_metadata = {
            "novelty_checks_performed": 0,
            "novelty_total_cost": 0.0,
            "novelty_explanation": "",
            "max_similarity": 0.0,
            "similarity_scores": [],
        }

        # LLM-only branch (no embedding configured / available):
        # compare proposed code against parent + up to 2 real siblings in one LLM call.
        if not code_embedding:
            return self._assess_novelty_llm_only(
                exec_fname, parent_program, database, novelty_metadata
            )

        for attempt in range(self.max_novelty_attempts):
            # Compute similarities with programs in island
            similarity_scores = database.compute_similarity(
                code_embedding, parent_program.island_idx
            )

            if not similarity_scores:
                logger.info(
                    f"NOVELTY CHECK {attempt + 1}/{self.max_novelty_attempts}: "
                    "Accepting program due to no similarity scores."
                )
                novelty_metadata["similarity_scores"] = []
                return True, novelty_metadata

            max_similarity = max(similarity_scores)
            sorted_similarity_scores = sorted(similarity_scores, reverse=True)
            formatted_similarities = [f"{s:.2f}" for s in sorted_similarity_scores]

            logger.info(f"Top-5 similarity scores: {formatted_similarities[:5]}")

            novelty_metadata["max_similarity"] = max_similarity
            novelty_metadata["similarity_scores"] = similarity_scores

            if max_similarity <= self.similarity_threshold:
                logger.info(
                    f"NOVELTY CHECK {attempt + 1}/{self.max_novelty_attempts}: "
                    f"Accepting program due to low similarity "
                    f"({max_similarity:.3f} <= {self.similarity_threshold})"
                )
                return True, novelty_metadata

            # High similarity detected - check with LLM if configured
            should_reject = True
            novelty_cost = 0.0

            if self.novelty_llm_client is not None:
                # Get the most similar program for LLM comparison
                most_similar_program = database.get_most_similar_program(
                    code_embedding, parent_program.island_idx
                )

                if most_similar_program:
                    try:
                        # Read the current proposed code
                        proposed_code = Path(exec_fname).read_text(encoding="utf-8")
                        is_novel, explanation, cost = self.check_llm_novelty(
                            proposed_code, most_similar_program
                        )
                        should_reject = not is_novel
                        novelty_cost = cost
                        novelty_metadata["novelty_checks_performed"] += 1
                        novelty_metadata["novelty_total_cost"] += cost
                        novelty_metadata["novelty_explanation"] = explanation
                    except Exception as e:
                        logger.warning(f"Error reading code for novelty check: {e}")
                        should_reject = True  # Default to rejection on error

            if should_reject:
                logger.info(
                    f"NOVELTY CHECK {attempt + 1}/{self.max_novelty_attempts}: "
                    f"Rejecting program due to high similarity "
                    f"({max_similarity:.3f} > {self.similarity_threshold})"
                    + (
                        f" and LLM novelty check (cost: {novelty_cost:.4f})"
                        if novelty_cost > 0
                        else ""
                    )
                    + ". Retrying with different parent/inspirations."
                )
                # Continue to next attempt (rejection sampling)
                continue
            else:
                logger.info(
                    f"NOVELTY CHECK {attempt + 1}/{self.max_novelty_attempts}: "
                    f"Accepting program despite high similarity "
                    f"({max_similarity:.3f} > {self.similarity_threshold}) "
                    f"due to LLM novelty check (cost: {novelty_cost:.4f})."
                )
                return True, novelty_metadata

        # All attempts exhausted, reject the program
        logger.info(
            f"NOVELTY CHECK: Exhausted all {self.max_novelty_attempts} attempts, "
            "rejecting program."
        )
        return False, novelty_metadata

    def _assess_novelty_llm_only(
        self,
        exec_fname: str,
        parent_program: Program,
        database,
        novelty_metadata: dict,
    ) -> Tuple[bool, dict]:
        """No-embedding fallback: judge novelty via LLM against parent + siblings."""
        if self.novelty_llm_client is None:
            # Nothing to judge with; accept to preserve previous behavior.
            return True, novelty_metadata

        try:
            proposed_code = Path(exec_fname).read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Error reading code for LLM-only novelty check: {e}")
            return True, novelty_metadata

        siblings: List[Program] = []
        try:
            siblings = database.get_real_siblings(parent_program.id, k=2)
        except Exception as e:
            logger.warning(f"Error fetching real siblings: {e}")

        is_novel, explanation, cost = self.check_llm_novelty_multi(
            proposed_code, parent_program, siblings
        )
        novelty_metadata["novelty_checks_performed"] = 1
        novelty_metadata["novelty_total_cost"] = cost
        novelty_metadata["novelty_explanation"] = explanation

        verdict = "Accepting" if is_novel else "Rejecting"
        logger.info(
            f"NOVELTY CHECK (LLM-only, {len(siblings)} sibling(s)): {verdict} "
            f"(cost: {cost:.4f})."
        )
        return is_novel, novelty_metadata

    def check_llm_novelty_multi(
        self,
        proposed_code: str,
        parent_program: Program,
        siblings: List[Program],
    ) -> Tuple[bool, str, float]:
        """Judge novelty in one LLM call against parent + siblings."""
        if not self.novelty_llm_client:
            return True, "No novelty LLM configured", 0.0

        blocks = [
            f"**EXISTING CODE 1 (parent):**\n```{self.language}\n"
            f"{parent_program.code}\n```"
        ]
        for i, sib in enumerate(siblings, start=2):
            blocks.append(
                f"**EXISTING CODE {i} (sibling):**\n```{self.language}\n"
                f"{sib.code}\n```"
            )
        existing_blocks = "\n\n".join(blocks)

        user_msg = NOVELTY_MULTI_USER_MSG.format(
            language=self.language,
            proposed_code=proposed_code,
            existing_blocks=existing_blocks,
        )

        try:
            response = self.novelty_llm_client.query(
                msg=user_msg,
                system_msg=NOVELTY_SYSTEM_MSG,
                llm_kwargs=self.novelty_llm_client.get_kwargs(),
            )
            if response is None or response.content is None:
                logger.warning("Novelty LLM returned empty response")
                return True, "LLM response was empty", 0.0
            content = response.content.strip()
            api_cost = response.cost or 0.0
            is_novel = content.upper().startswith(
                "NOVEL"
            ) or content.upper().startswith("**NOVEL**")
            return is_novel, content, api_cost
        except Exception as e:
            logger.error(f"Error in multi-target novelty LLM check: {e}")
            return True, f"Error in novelty check: {e}", 0.0

    def check_llm_novelty(
        self, proposed_code: str, most_similar_program: Program
    ) -> Tuple[bool, str, float]:
        """
        Use LLM to judge if the proposed code is meaningfully different from
        the most similar program.

        Args:
            proposed_code: The newly generated code
            most_similar_program: The most similar existing program

        Returns:
            Tuple of (is_novel, explanation, api_cost)
        """
        if not self.novelty_llm_client:
            logger.debug("Novelty LLM not configured, skipping novelty check")
            return True, "No novelty LLM configured", 0.0

        user_msg = NOVELTY_USER_MSG.format(
            language=self.language,
            existing_code=most_similar_program.code,
            proposed_code=proposed_code,
        )

        try:
            response = self.novelty_llm_client.query(
                msg=user_msg,
                system_msg=NOVELTY_SYSTEM_MSG,
                llm_kwargs=self.novelty_llm_client.get_kwargs(),
            )

            if response is None or response.content is None:
                logger.warning("Novelty LLM returned empty response")
                return True, "LLM response was empty", 0.0

            content = response.content.strip()
            api_cost = response.cost or 0.0

            # Parse the response
            is_novel = content.upper().startswith(
                "NOVEL"
            ) or content.upper().startswith("**NOVEL**")
            explanation = content
            return is_novel, explanation, api_cost

        except Exception as e:
            logger.error(f"Error in novelty LLM check: {e}")
            return True, f"Error in novelty check: {e}", 0.0

    def log_novelty_skip_message(self, reason: str) -> None:
        """Log a message about skipping novelty check."""
        logger.info(f"NOVELTY CHECK: Skipping rejection sampling - {reason}")
