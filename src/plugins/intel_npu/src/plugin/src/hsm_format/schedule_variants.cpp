// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/schedule_variants.hpp"

#include <algorithm>

#include "hsm_format/compiler_schedules_sections.hpp"
#include "hsm_format/runtime_requirements.hpp"

namespace {

using namespace intel_npu;

bool is_special_token(const std::shared_ptr<CREToken>& token, const CRESpecialTokenCode code) {
    if (!is_cre_special_token(token)) {
        return false;
    }
    return std::static_pointer_cast<CRESpecialToken>(token)->get_code() == code;
}

/**
 * @return The ID of the section instance named at the given position of the expression, if the section is of the given
 * type and its ID is given. std::nullopt otherwise.
 */
std::optional<SectionID> get_instance_at(const std::vector<std::shared_ptr<CREToken>>& expression,
                                         const size_t position,
                                         const SectionTypeCode type) {
    if (position + 1 >= expression.size() || !is_section_type(expression.at(position)) ||
        !is_section_id(expression.at(position + 1))) {
        return std::nullopt;
    }
    if (std::static_pointer_cast<SectionType>(expression.at(position))->get_code() != type) {
        return std::nullopt;
    }
    return *std::static_pointer_cast<SectionID>(expression.at(position + 1));
}

/**
 * @return The positions delimiting the innermost brackets that enclose the given position: the one following the
 * opening bracket, and the one of the closing bracket. If no brackets enclose the position, the whole expression is
 * delimited.
 */
std::pair<size_t, size_t> get_enclosing_brackets(const std::vector<std::shared_ptr<CREToken>>& expression,
                                                 const size_t position) {
    size_t begin = 0;
    size_t depth = 0;
    for (size_t index = position; index-- > 0;) {
        if (is_special_token(expression.at(index), CRESpecialTokenCode::CLOSE)) {
            ++depth;
        } else if (is_special_token(expression.at(index), CRESpecialTokenCode::OPEN)) {
            if (depth == 0) {
                begin = index + 1;
                break;
            }
            --depth;
        }
    }

    size_t end = expression.size();
    depth = 0;
    for (size_t index = position + 1; index < expression.size(); ++index) {
        if (is_special_token(expression.at(index), CRESpecialTokenCode::OPEN)) {
            ++depth;
        } else if (is_special_token(expression.at(index), CRESpecialTokenCode::CLOSE)) {
            if (depth == 0) {
                end = index;
                break;
            }
            --depth;
        }
    }

    return {begin, end};
}

}  // namespace

namespace intel_npu {

void register_schedule_variants(HSMSectionsRegistry& registry, const std::vector<std::shared_ptr<IGraph>>& graphs) {
    for (const std::shared_ptr<IGraph>& graph : graphs) {
        OPENVINO_ASSERT(graph, "Cannot register the schedules of a null graph");
        switch (graph->get_kind()) {
        case GraphKind::Weightless:
            registry.register_section(std::make_shared<ELFInitSchedulesSection>(graph));
            [[fallthrough]];
        case GraphKind::Weightful:
            registry.register_section(std::make_shared<ELFMainScheduleSection>(graph));
            break;
        default:
            OPENVINO_THROW("Only the schedules of weightful and weightless graphs can be registered as variants");
        }
    }
}

std::vector<ScheduleVariant> collect_schedule_variants(
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>& sections) {
    std::vector<std::shared_ptr<ELFMainScheduleSection>> main_schedules;
    std::vector<std::shared_ptr<ELFInitSchedulesSection>> init_schedules;
    for (const auto& [section_id, section] : sections) {
        if (section->get_type() == SectionTypeCode::ELF_MAIN_SCHEDULE) {
            main_schedules.push_back(std::dynamic_pointer_cast<ELFMainScheduleSection>(section));
            OPENVINO_ASSERT(main_schedules.back(), "Unexpected class for an ELF main schedule section");
        } else if (section->get_type() == SectionTypeCode::ELF_INIT_SCHEDULES) {
            init_schedules.push_back(std::dynamic_pointer_cast<ELFInitSchedulesSection>(section));
            OPENVINO_ASSERT(init_schedules.back(), "Unexpected class for an ELF init schedules section");
        }
    }

    // The order of registration is the order of preference
    std::sort(main_schedules.begin(), main_schedules.end(), [](const auto& lhs, const auto& rhs) {
        return lhs->get_id().value() < rhs->get_id().value();
    });

    std::vector<ScheduleVariant> variants;
    variants.reserve(main_schedules.size());
    for (const std::shared_ptr<ELFMainScheduleSection>& main_schedule : main_schedules) {
        ScheduleVariant variant{main_schedule->get_id().value(), std::nullopt};

        const std::shared_ptr<IGraph> graph = main_schedule->get_graph();
        if (graph != nullptr) {
            const auto init_schedules_it =
                std::find_if(init_schedules.begin(), init_schedules.end(), [&graph](const auto& init_schedule) {
                    return init_schedule->get_graph() == graph;
                });
            if (init_schedules_it != init_schedules.end()) {
                variant.init_schedules_id = (*init_schedules_it)->get_id().value();
            }
        }

        variants.push_back(variant);
    }

    return variants;
}

std::vector<std::shared_ptr<CREToken>> build_schedule_variants_subexpression(
    const std::vector<ScheduleVariant>& variants) {
    if (variants.empty()) {
        return {};
    }

    std::vector<std::shared_ptr<CREToken>> subexpression{CRE::OPEN_PTR};
    for (size_t index = 0; index < variants.size(); ++index) {
        if (index > 0) {
            subexpression.push_back(CRE::OR_PTR);
        }

        const ScheduleVariant& variant = variants.at(index);
        subexpression.push_back(CRE::OPEN_PTR);
        subexpression.push_back(std::make_shared<SectionType>(SectionTypeCode::ELF_MAIN_SCHEDULE));
        subexpression.push_back(std::make_shared<SectionID>(variant.main_schedule_id));
        if (variant.init_schedules_id.has_value()) {
            subexpression.push_back(CRE::AND_PTR);
            subexpression.push_back(std::make_shared<SectionType>(SectionTypeCode::ELF_INIT_SCHEDULES));
            subexpression.push_back(std::make_shared<SectionID>(variant.init_schedules_id.value()));
        }
        subexpression.push_back(CRE::CLOSE_PTR);
    }
    subexpression.push_back(CRE::CLOSE_PTR);

    return subexpression;
}

std::vector<ScheduleVariant> find_schedule_variants(const CRE& cre) {
    const std::vector<std::shared_ptr<CREToken>> expression = cre.get_expression();

    std::vector<ScheduleVariant> variants;
    for (size_t position = 0; position < expression.size(); ++position) {
        const std::optional<SectionID> main_schedule_id =
            get_instance_at(expression, position, SectionTypeCode::ELF_MAIN_SCHEDULE);
        if (!main_schedule_id.has_value()) {
            continue;
        }

        ScheduleVariant variant{main_schedule_id.value(), std::nullopt};

        // The init schedules of the variant are found next to its main schedule, within the same brackets
        const auto [begin, end] = get_enclosing_brackets(expression, position);
        size_t main_schedules_count = 0;
        std::vector<SectionID> init_schedules_ids;
        for (size_t index = begin; index < end; ++index) {
            if (get_instance_at(expression, index, SectionTypeCode::ELF_MAIN_SCHEDULE).has_value()) {
                ++main_schedules_count;
            } else if (const auto init_schedules_id =
                           get_instance_at(expression, index, SectionTypeCode::ELF_INIT_SCHEDULES)) {
                init_schedules_ids.push_back(init_schedules_id.value());
            }
        }

        if (main_schedules_count == 1 && !init_schedules_ids.empty()) {
            OPENVINO_ASSERT(init_schedules_ids.size() == 1,
                            "The schedule variant of ",
                            section_type_and_id_to_string(SectionTypeCode::ELF_MAIN_SCHEDULE, variant.main_schedule_id),
                            " names several ELF init schedules sections");
            variant.init_schedules_id = init_schedules_ids.front();
        }

        variants.push_back(variant);
    }

    return variants;
}

std::optional<size_t> pick_schedule_variant(const std::vector<ScheduleVariant>& variants,
                                            const RuntimeRequirementsEvaluationResult& evaluation_result,
                                            const std::unordered_set<SectionID>& listed_section_ids) {
    const auto evaluation_of = [&evaluation_result](const SectionID& id) -> std::optional<ov::CompatibilityCheck> {
        const auto it = evaluation_result.instance_evaluations.find(id);
        return it != evaluation_result.instance_evaluations.end() ? std::make_optional(it->second) : std::nullopt;
    };

    for (size_t index = 0; index < variants.size(); ++index) {
        const SectionID& main_schedule_id = variants.at(index).main_schedule_id;
        if (evaluation_of(main_schedule_id) == ov::CompatibilityCheck::SUPPORTED &&
            listed_section_ids.contains(main_schedule_id)) {
            return index;
        }
    }

    for (size_t index = 0; index < variants.size(); ++index) {
        const SectionID& main_schedule_id = variants.at(index).main_schedule_id;
        if (evaluation_of(main_schedule_id) != ov::CompatibilityCheck::UNSUPPORTED &&
            listed_section_ids.contains(main_schedule_id)) {
            return index;
        }
    }

    return std::nullopt;
}

std::unordered_set<SectionID> get_sections_of_other_schedule_variants(const std::vector<ScheduleVariant>& variants,
                                                                      const size_t kept_variant_index) {
    OPENVINO_ASSERT(kept_variant_index < variants.size(), "Invalid schedule variant index");

    std::unordered_set<SectionID> section_ids;
    for (size_t index = 0; index < variants.size(); ++index) {
        if (index == kept_variant_index) {
            continue;
        }

        const ScheduleVariant& variant = variants.at(index);
        section_ids.insert(variant.main_schedule_id);
        if (variant.init_schedules_id.has_value()) {
            section_ids.insert(variant.init_schedules_id.value());
        }
    }

    // Never skip a section of the kept variant, even if another variant names it as well
    const ScheduleVariant& kept_variant = variants.at(kept_variant_index);
    section_ids.erase(kept_variant.main_schedule_id);
    if (kept_variant.init_schedules_id.has_value()) {
        section_ids.erase(kept_variant.init_schedules_id.value());
    }

    return section_ids;
}

void verify_schedule_variant(const HSMSectionsRegistry& registry,
                             const std::vector<ScheduleVariant>& variants,
                             const size_t kept_variant_index) {
    OPENVINO_ASSERT(kept_variant_index < variants.size(), "Invalid schedule variant index");

    const ScheduleVariant& kept_variant = variants.at(kept_variant_index);
    OPENVINO_ASSERT(registry.retrieve_section(kept_variant.main_schedule_id) != nullptr,
                    "The section ",
                    section_type_and_id_to_string(SectionTypeCode::ELF_MAIN_SCHEDULE, kept_variant.main_schedule_id),
                    " of the picked schedule variant is missing or could not be parsed");
    if (kept_variant.init_schedules_id.has_value()) {
        OPENVINO_ASSERT(
            registry.retrieve_section(kept_variant.init_schedules_id.value()) != nullptr,
            "The section ",
            section_type_and_id_to_string(SectionTypeCode::ELF_INIT_SCHEDULES, kept_variant.init_schedules_id.value()),
            " of the picked schedule variant is missing or could not be parsed");
    }

    for (const SectionID& id : get_sections_of_other_schedule_variants(variants, kept_variant_index)) {
        OPENVINO_ASSERT(registry.retrieve_section(id) == nullptr,
                        "The section ",
                        id.get_value(),
                        " belongs to a schedule variant that has not been picked");
    }
}

}  // namespace intel_npu
