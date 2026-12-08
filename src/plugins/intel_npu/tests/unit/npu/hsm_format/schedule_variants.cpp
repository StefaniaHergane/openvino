// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/schedule_variants.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "hsm_format/compiler_schedules_sections.hpp"
#include "hsm_format/hsm_sections_registry.hpp"
#include "hsm_format/runtime_requirements.hpp"
#include "utils.hpp"

using namespace intel_npu;
using testing::_;

namespace {

const ScheduleVariant WEIGHTLESS_VARIANT_A{SectionID(1), SectionID(0)};
const ScheduleVariant WEIGHTLESS_VARIANT_B{SectionID(3), SectionID(2)};
const ScheduleVariant WEIGHTFUL_VARIANT_A{SectionID(1), std::nullopt};
const ScheduleVariant WEIGHTFUL_VARIANT_B{SectionID(2), std::nullopt};

constexpr std::string_view WEIGHTLESS_VARIANTS_CRE =
    "OPEN.OPEN.ELF_MAIN_SCHEDULE_1.AND.ELF_INIT_SCHEDULES_0.CLOSE.OR.OPEN.ELF_MAIN_SCHEDULE_3.AND.ELF_INIT_SCHEDULES_2."
    "CLOSE.CLOSE";

std::shared_ptr<ELFMainScheduleSection> create_main_schedule_section() {
    return std::make_shared<ELFMainScheduleSection>(ov::Tensor(ov::element::Type_t::u8, ov::Shape({4})));
}

std::shared_ptr<ELFInitSchedulesSection> create_init_schedules_section() {
    return std::make_shared<ELFInitSchedulesSection>(
        std::vector<ov::Tensor>{ov::Tensor(ov::element::Type_t::u8, ov::Shape({4}))});
}

/**
 * @brief Registers the sections of the given variants under their IDs, the way a parsed blob would.
 */
HSMSectionsRegistry create_registry(const std::vector<ScheduleVariant>& variants) {
    HSMSectionsRegistry registry;
    for (const ScheduleVariant& variant : variants) {
        if (variant.init_schedules_id.has_value()) {
            registry.register_section(create_init_schedules_section(), variant.init_schedules_id);
        }
        registry.register_section(create_main_schedule_section(), variant.main_schedule_id);
    }
    return registry;
}

RuntimeRequirementsEvaluationResult create_evaluation_result(
    const std::unordered_map<SectionID, ov::CompatibilityCheck>& instance_evaluations) {
    return {ov::CompatibilityCheck::SUPPORTED, {}, instance_evaluations};
}

}  // namespace

using ScheduleVariantsTest = ::testing::Test;

TEST_F(ScheduleVariantsTest, BuildSubexpressionOfNoVariant) {
    ASSERT_TRUE(build_schedule_variants_subexpression({}).empty());
}

TEST_F(ScheduleVariantsTest, BuildSubexpressionOfWeightlessVariants) {
    const CRE cre(build_schedule_variants_subexpression({WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B}));
    ASSERT_EQ(cre.to_string(), WEIGHTLESS_VARIANTS_CRE);
}

TEST_F(ScheduleVariantsTest, BuildSubexpressionOfWeightfulVariants) {
    const CRE cre(build_schedule_variants_subexpression({WEIGHTFUL_VARIANT_A, WEIGHTFUL_VARIANT_B}));
    ASSERT_EQ(cre.to_string(), "OPEN.OPEN.ELF_MAIN_SCHEDULE_1.CLOSE.OR.OPEN.ELF_MAIN_SCHEDULE_2.CLOSE.CLOSE");
}

TEST_F(ScheduleVariantsTest, FindVariantsRoundTrip) {
    const std::vector<ScheduleVariant> weightless_variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    ASSERT_EQ(find_schedule_variants(CRE(build_schedule_variants_subexpression(weightless_variants))),
              weightless_variants);

    const std::vector<ScheduleVariant> weightful_variants{WEIGHTFUL_VARIANT_A, WEIGHTFUL_VARIANT_B};
    ASSERT_EQ(find_schedule_variants(CRE(build_schedule_variants_subexpression(weightful_variants))),
              weightful_variants);
}

/**
 * @brief The variants keep their meaning once the subexpression is tied to others, and once it is serialized.
 */
TEST_F(ScheduleVariantsTest, FindVariantsAmongOtherSubexpressions) {
    CRE cre({std::make_shared<SectionType>(SectionTypeCode::IO_LAYOUTS)});
    cre.append_to_expression(build_schedule_variants_subexpression({WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B}));
    cre.append_to_expression(std::make_shared<SectionType>(SectionTypeCode::BATCH_SIZE));

    const std::vector<ScheduleVariant> expected{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    ASSERT_EQ(find_schedule_variants(cre), expected);
    ASSERT_EQ(find_schedule_variants(CRE::from_string(cre.to_string())), expected);
}

/**
 * @brief A model holding a single schedule names the init schedules by type only: there is no variant to pair them
 * with.
 */
TEST_F(ScheduleVariantsTest, FindSingleVariant) {
    const CRE cre = CRE::from_string("ELF_INIT_SCHEDULES.AND.OPEN.ELF_MAIN_SCHEDULE_1.CLOSE");
    const std::vector<ScheduleVariant> expected{WEIGHTFUL_VARIANT_A};
    ASSERT_EQ(find_schedule_variants(cre), expected);
}

TEST_F(ScheduleVariantsTest, FindNoVariant) {
    ASSERT_TRUE(find_schedule_variants(CRE()).empty());
    ASSERT_TRUE(find_schedule_variants(CRE::from_string("DYNAMIC_SCHEDULE_0")).empty());
}

TEST_F(ScheduleVariantsTest, FindVariantNamingSeveralInitSchedules) {
    const CRE cre = CRE::from_string(
        "OPEN.ELF_MAIN_SCHEDULE_1.AND.ELF_INIT_SCHEDULES_0.AND.ELF_INIT_SCHEDULES_2.CLOSE.OR.ELF_MAIN_SCHEDULE_3");
    OV_EXPECT_THROW(find_schedule_variants(cre), ov::Exception, _);
}

/**
 * @brief Sections holding their schedules as tensors cannot be paired, since only the graph tells which init schedules
 * belong to which main schedule.
 */
TEST_F(ScheduleVariantsTest, CollectVariantsInOrderOfRegistration) {
    HSMSectionsRegistry registry;
    registry.register_section(create_main_schedule_section(), SectionID(5));
    registry.register_section(create_init_schedules_section(), SectionID(4));
    registry.register_section(create_main_schedule_section(), SectionID(2));

    std::unordered_map<SectionID, std::shared_ptr<ISection>> sections;
    for (const auto& section : registry.get_write_queue()) {
        sections.emplace(section->get_id().value(), section);
    }

    const std::vector<ScheduleVariant> expected{{SectionID(2), std::nullopt}, {SectionID(5), std::nullopt}};
    ASSERT_EQ(collect_schedule_variants(sections), expected);
}

TEST_F(ScheduleVariantsTest, PickTheFirstSupportedVariant) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    const HSMSectionsRegistry registry = create_registry(variants);

    ASSERT_EQ(pick_schedule_variant(variants,
                                    create_evaluation_result({{WEIGHTLESS_VARIANT_A.main_schedule_id,
                                                               ov::CompatibilityCheck::SUPPORTED}}),
                                    registry),
              size_t{0});
    ASSERT_EQ(
        pick_schedule_variant(
            variants,
            create_evaluation_result(
                {{WEIGHTLESS_VARIANT_A.main_schedule_id, ov::CompatibilityCheck::UNSUPPORTED},
                 {WEIGHTLESS_VARIANT_B.main_schedule_id, ov::CompatibilityCheck::SUPPORTED}}),
            registry),
        size_t{1});
}

/**
 * @brief A supported variant is preferred over a preceding one whose support could not be determined.
 */
TEST_F(ScheduleVariantsTest, PickSupportedVariantOverUndeterminedOne) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    const HSMSectionsRegistry registry = create_registry(variants);

    ASSERT_EQ(
        pick_schedule_variant(
            variants,
            create_evaluation_result(
                {{WEIGHTLESS_VARIANT_A.main_schedule_id, ov::CompatibilityCheck::NOT_APPLICABLE},
                 {WEIGHTLESS_VARIANT_B.main_schedule_id, ov::CompatibilityCheck::SUPPORTED}}),
            registry),
        size_t{1});
}

TEST_F(ScheduleVariantsTest, PickTheFirstUndeterminedVariant) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    const HSMSectionsRegistry registry = create_registry(variants);

    ASSERT_EQ(
        pick_schedule_variant(
            variants,
            create_evaluation_result(
                {{WEIGHTLESS_VARIANT_A.main_schedule_id, ov::CompatibilityCheck::UNSUPPORTED},
                 {WEIGHTLESS_VARIANT_B.main_schedule_id, ov::CompatibilityCheck::NOT_APPLICABLE}}),
            registry),
        size_t{1});
    ASSERT_EQ(pick_schedule_variant(variants, create_evaluation_result({}), registry), size_t{0});
}

TEST_F(ScheduleVariantsTest, PickNoVariant) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};

    // All evaluated as unsupported
    ASSERT_FALSE(pick_schedule_variant(variants,
                                       create_evaluation_result(
                                           {{WEIGHTLESS_VARIANT_A.main_schedule_id, ov::CompatibilityCheck::UNSUPPORTED},
                                            {WEIGHTLESS_VARIANT_B.main_schedule_id, ov::CompatibilityCheck::UNSUPPORTED}}),
                                       create_registry(variants))
                     .has_value());

    // Supported, but not parsed
    ASSERT_FALSE(pick_schedule_variant(variants,
                                       create_evaluation_result({{WEIGHTLESS_VARIANT_A.main_schedule_id,
                                                                  ov::CompatibilityCheck::SUPPORTED}}),
                                       HSMSectionsRegistry())
                     .has_value());
}

/**
 * @brief The variants are evaluated in order of preference, and the evaluation stops at the first supported one.
 */
TEST_F(ScheduleVariantsTest, EvaluateAndPickVariant) {
    const auto main_schedule_type = SectionType(SectionTypeCode::ELF_MAIN_SCHEDULE);
    const auto init_schedules_type = SectionType(SectionTypeCode::ELF_INIT_SCHEDULES);
    const ScheduleVariant variant_c{SectionID(5), SectionID(4)};
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B, variant_c};

    RuntimeRequirements runtime_requirements(
        {{WEIGHTLESS_VARIANT_A.main_schedule_id, std::string(STRING_THAT_EVALUATES_TO_UNSUPPORTED)},
         {WEIGHTLESS_VARIANT_B.main_schedule_id, std::string(STRING_THAT_EVALUATES_TO_SUPPORTED)},
         {variant_c.main_schedule_id, std::string(STRING_THAT_EVALUATES_TO_SUPPORTED)}},
        CRE(build_schedule_variants_subexpression(variants)),
        {{SectionID(0), init_schedules_type},
         {SectionID(1), main_schedule_type},
         {SectionID(2), init_schedules_type},
         {SectionID(3), main_schedule_type},
         {SectionID(4), init_schedules_type},
         {SectionID(5), main_schedule_type}});
    ASSERT_FALSE(runtime_requirements.get_evaluation_result().has_value());

    const RuntimeRequirementsEvaluationResult evaluation_result = runtime_requirements.check_compatibility(
        {},
        {{SectionTypeCode::ELF_MAIN_SCHEDULE, std::make_shared<MockInstanceEvaluator>()}});
    ASSERT_EQ(evaluation_result.final_result, ov::CompatibilityCheck::SUPPORTED);
    ASSERT_TRUE(runtime_requirements.get_evaluation_result().has_value());
    ASSERT_EQ(runtime_requirements.get_evaluation_result()->instance_evaluations, evaluation_result.instance_evaluations);
    // The last variant is not evaluated
    ASSERT_FALSE(evaluation_result.instance_evaluations.contains(variant_c.main_schedule_id));

    ASSERT_EQ(find_schedule_variants(runtime_requirements.get_cre()), variants);
    ASSERT_EQ(pick_schedule_variant(variants, evaluation_result, create_registry(variants)), size_t{1});
}

TEST_F(ScheduleVariantsTest, KeepVariant) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    HSMSectionsRegistry registry = create_registry(variants);
    registry.register_section(std::make_shared<MockSection>());

    keep_schedule_variant(registry, variants, 1);

    ASSERT_EQ(registry.retrieve_section(WEIGHTLESS_VARIANT_A.main_schedule_id), nullptr);
    ASSERT_EQ(registry.retrieve_section(WEIGHTLESS_VARIANT_A.init_schedules_id.value()), nullptr);
    ASSERT_NE(registry.retrieve_section(WEIGHTLESS_VARIANT_B.main_schedule_id), nullptr);
    ASSERT_NE(registry.retrieve_section(WEIGHTLESS_VARIANT_B.init_schedules_id.value()), nullptr);
    ASSERT_EQ(registry.count_sections_of_type(SectionTypeCode::ELF_MAIN_SCHEDULE), 1);
    ASSERT_EQ(registry.count_sections_of_type(SectionTypeCode::ELF_INIT_SCHEDULES), 1);
    ASSERT_EQ(registry.get_write_queue().size(), 3);
}

/**
 * @brief The sections of unsupported variants are not parsed. Keeping another variant should not fail because of them.
 */
TEST_F(ScheduleVariantsTest, KeepVariantWhenOthersWereNotParsed) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    HSMSectionsRegistry registry = create_registry({WEIGHTLESS_VARIANT_B});

    OV_ASSERT_NO_THROW(keep_schedule_variant(registry, variants, 1));
    ASSERT_EQ(registry.get_write_queue().size(), 2);
}

TEST_F(ScheduleVariantsTest, KeepMissingVariant) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    HSMSectionsRegistry registry = create_registry({WEIGHTLESS_VARIANT_A});

    OV_EXPECT_THROW(keep_schedule_variant(registry, variants, 1), ov::Exception, _);
    OV_EXPECT_THROW(keep_schedule_variant(registry, variants, 2), ov::Exception, _);
}
