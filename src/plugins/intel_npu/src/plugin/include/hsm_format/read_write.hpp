// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <optional>
#include <unordered_set>

#include "hsm_format/hsm_sections_registry.hpp"
#include "hsm_format/runtime_requirements.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "openvino/runtime/hsm_reader.hpp"

namespace intel_npu::hsm {

/**
 * @brief What @ref read_from extracted from an NPU formatted HSM container.
 */
struct ReadResult {
    /**
     * @brief All sections parsed during the call. Sections evaluated as unsupported are not parsed.
     */
    HSMSectionsRegistry registry;
    /**
     * @brief The runtime requirements of the compiled model, if a runtime requirements section was found and parsed.
     */
    std::optional<RuntimeRequirements> runtime_requirements;
    /**
     * @brief The evaluation of the runtime requirements, which decided how each section was handled (mandatory,
     * optional or skipped). Present whenever @ref runtime_requirements is.
     * @details Belongs to this read only: it depends on the evaluators passed to @ref read_from, i.e. on the device the
     * compiled model is imported on.
     */
    std::optional<RuntimeRequirementsEvaluationResult> evaluation_result;
};

/**
 * @brief Parses the NPU formatted HSM container and places the resulted sections inside a new registry.
 * @details The first parsing step is to look for a runtime requirements section and evaluate it. If the runtime
 * requirements could not be evaluated for whatever reason, then all sections are considered optional. Otherwise, the
 * handling of each section will depend on the evaluation results. Some sections will be considered mandatory. The
 * others will be either skipped or parsed optionally.
 *
 * @param base_reader The OV common reader, used to extract the payload of each section.
 * @param readers Handlers capable of taking a buffer formatted according to a section type and turning it into a
 * section instance of the same type.
 * @param type_evaluators Teach the CRE how to evaluate the section types contained within. Note that missing entries
 * will be evaluated to "supported" by default.
 * @param instance_evaluators Teach the CRE how to evaluate every section instance of a given type. Note that missing
 * entries will be evaluated to "supported" by default.
 * @return A blob sections registry containing all sections parsed during the call. If a runtime requirements section
 * was found and evaluated, then the call will also return the runtime requirements object and their evaluation.
 * @note Equivalent to @ref read_runtime_requirements followed by @ref read_sections, with no section skipped on
 * request. Use these two directly to decide which sections to skip based on the evaluation of the runtime requirements.
 */
ReadResult read_from(
    ov::runtime::hsm::Reader& base_reader,
    const std::unordered_map<SectionType, ov::runtime::hsm::SectionDecoder<std::shared_ptr<ISection>>>& readers,
    const std::unordered_map<SectionType, std::shared_ptr<ISectionTypeEvaluator>>& type_evaluators,
    const std::unordered_map<SectionType, std::shared_ptr<ISectionInstanceEvaluator>>& instance_evaluators);

/**
 * @brief What @ref read_runtime_requirements extracted from an NPU formatted HSM container.
 */
struct RuntimeRequirementsReadResult {
    /**
     * @brief The runtime requirements of the compiled model, if a runtime requirements section was found and parsed.
     */
    std::optional<RuntimeRequirements> runtime_requirements;
    /**
     * @brief The evaluation of the runtime requirements. Present whenever @ref runtime_requirements is.
     */
    std::optional<RuntimeRequirementsEvaluationResult> evaluation_result;
    /**
     * @brief The IDs of the sections listed by the manifest that @ref read_sections handles: the common and NPU
     * specific ones, apart from the runtime requirements. None of them has been decoded yet.
     */
    std::unordered_set<SectionID> listed_section_ids;
};

/**
 * @brief First step of @ref read_from: parses and evaluates the runtime requirements only.
 * @details No other section is decoded, so that the caller may choose which sections to skip, see @ref read_sections.
 * @throws ov::Exception if the runtime requirements are evaluated as unsupported.
 */
RuntimeRequirementsReadResult read_runtime_requirements(
    ov::runtime::hsm::Reader& base_reader,
    const std::unordered_map<SectionType, ov::runtime::hsm::SectionDecoder<std::shared_ptr<ISection>>>& readers,
    const std::unordered_map<SectionType, std::shared_ptr<ISectionTypeEvaluator>>& type_evaluators,
    const std::unordered_map<SectionType, std::shared_ptr<ISectionInstanceEvaluator>>& instance_evaluators);

/**
 * @brief Second step of @ref read_from: parses the sections and places them inside a new registry.
 * @details Each section is handled according to the evaluation of the runtime requirements (mandatory, optional or
 * skipped), see @ref read_from.
 * @param evaluation_result The evaluation returned by @ref read_runtime_requirements, if any.
 * @param skipped_section_ids Sections that the caller does not need, e.g. the schedules of the schedule variants it
 * does not import. They are not decoded, whatever their evaluation, and do not end up in the registry.
 */
HSMSectionsRegistry read_sections(
    ov::runtime::hsm::Reader& base_reader,
    const std::unordered_map<SectionType, ov::runtime::hsm::SectionDecoder<std::shared_ptr<ISection>>>& readers,
    const std::optional<RuntimeRequirementsEvaluationResult>& evaluation_result,
    const std::unordered_set<SectionID>& skipped_section_ids = {});

/**
 * @brief Writes all sections found in the registry and their runtime requirements to the provided stream using the HSM
 * format.
 */
void write_to(std::ostream& stream, const HSMSectionsRegistry& hsm_sections_registry);

}  // namespace intel_npu::hsm
