// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "hsm_format/cre.hpp"
#include "hsm_format/hsm_sections_registry.hpp"
#include "hsm_format/isection.hpp"
#include "intel_npu/common/igraph.hpp"

namespace intel_npu {

/**
 * @brief The schedules of one variant of a compiled model: an ELF main schedule and, if the model is weightless, the
 * ELF init schedules that go with it.
 * @details A compiled model may hold several variants of its schedules, e.g. one per device variant (such as the tile
 * count) of the platform it was compiled for. Only one of them is needed to run the model. The runtime requirements
 * relate the variants through the CRE, as a disjunction listed in order of preference:
 *
 * ((ELF_MAIN_SCHEDULE_a AND ELF_INIT_SCHEDULES_b) OR (ELF_MAIN_SCHEDULE_c AND ELF_INIT_SCHEDULES_d) OR ...)
 *
 * The compiled model is therefore supported if any of its variants is. Since the evaluation of an "OR" stops at its
 * first supported operand, the variant to import is the first one whose main schedule has been evaluated as supported.
 */
struct ScheduleVariant {
    SectionID main_schedule_id;
    /**
     * @note Present only if the compiled model is weightless.
     */
    std::optional<SectionID> init_schedules_id;

    bool operator==(const ScheduleVariant& other) const = default;
};

/**
 * @brief Registers the schedules of each graph as one schedule variant: the ELF init schedules section (weightless
 * graphs only), followed by the ELF main schedule section.
 * @param graphs Weightful or weightless graphs, in order of preference: the first one is preferred.
 * @throws ov::Exception if a graph is null or dynamic.
 */
void register_schedule_variants(HSMSectionsRegistry& registry, const std::vector<std::shared_ptr<IGraph>>& graphs);

/**
 * @brief Gathers the schedule variants among the given registered sections.
 * @details There is one variant per ELF main schedule section. The variants follow the order of the IDs of their main
 * schedules, i.e. the order in which these have been registered. The ELF init schedules section of a variant is the one
 * holding the same graph as its main schedule.
 */
std::vector<ScheduleVariant> collect_schedule_variants(
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>& sections);

/**
 * @brief Builds the CRE subexpression relating the given schedule variants, see @ref ScheduleVariant.
 * @details Each variant is enclosed in brackets, and so is the whole subexpression, so that it keeps its meaning
 * regardless of the subexpressions it gets tied to.
 */
std::vector<std::shared_ptr<CREToken>> build_schedule_variants_subexpression(
    const std::vector<ScheduleVariant>& variants);

/**
 * @brief Finds the schedule variants related by the given CRE, in order of preference.
 * @details Every ELF main schedule named by the CRE makes one variant. The ELF init schedules of a variant are the ones
 * named within the innermost brackets enclosing its main schedule, provided these brackets enclose no other main
 * schedule.
 * @throws ov::Exception if the brackets enclosing a main schedule name several ELF init schedules sections.
 */
std::vector<ScheduleVariant> find_schedule_variants(const CRE& cre);

/**
 * @brief Picks the schedule variant to import among the ones found within a parsed compiled model.
 * @details The preferred variant whose main schedule has been evaluated as supported is picked. If none has (e.g. the
 * driver and the compiler cannot evaluate the requirements of the schedules), the preferred variant whose main
 * schedule has been parsed and has not been evaluated as unsupported is picked instead.
 * @param variants The variants of the compiled model, in order of preference.
 * @param evaluation_result The evaluation of the runtime requirements of the compiled model.
 * @param registry The sections parsed from the compiled model. Unsupported sections are not parsed.
 * @return The index of the variant to import, or std::nullopt if none can be imported.
 */
std::optional<size_t> pick_schedule_variant(const std::vector<ScheduleVariant>& variants,
                                            const RuntimeRequirementsEvaluationResult& evaluation_result,
                                            const HSMSectionsRegistry& registry);

/**
 * @brief Removes the sections of all schedule variants but the given one from the registry.
 * @details The compiled model then holds a single variant of its schedules, the way it would have been compiled for
 * the device it is imported on.
 * @throws ov::Exception if a section of the kept variant is missing from the registry.
 */
void keep_schedule_variant(HSMSectionsRegistry& registry,
                           const std::vector<ScheduleVariant>& variants,
                           const size_t kept_variant_index);

}  // namespace intel_npu
