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

/**
 * @brief The IDs of the sections of the given variants, the way the manifest of a blob would list them.
 */
std::unordered_set<SectionID> list_sections(const std::vector<ScheduleVariant>& variants) {
    std::unordered_set<SectionID> section_ids;
    for (const ScheduleVariant& variant : variants) {
        section_ids.insert(variant.main_schedule_id);
        if (variant.init_schedules_id.has_value()) {
            section_ids.insert(variant.init_schedules_id.value());
        }
    }
    return section_ids;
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
    const std::unordered_set<SectionID> listed_section_ids = list_sections(variants);

    ASSERT_EQ(pick_schedule_variant(variants,
                                    create_evaluation_result({{WEIGHTLESS_VARIANT_A.main_schedule_id,
                                                               ov::CompatibilityCheck::SUPPORTED}}),
                                    listed_section_ids),
              size_t{0});
    ASSERT_EQ(
        pick_schedule_variant(
            variants,
            create_evaluation_result(
                {{WEIGHTLESS_VARIANT_A.main_schedule_id, ov::CompatibilityCheck::UNSUPPORTED},
                 {WEIGHTLESS_VARIANT_B.main_schedule_id, ov::CompatibilityCheck::SUPPORTED}}),
            listed_section_ids),
        size_t{1});
}

/**
 * @brief A supported variant is preferred over a preceding one whose support could not be determined.
 */
TEST_F(ScheduleVariantsTest, PickSupportedVariantOverUndeterminedOne) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    const std::unordered_set<SectionID> listed_section_ids = list_sections(variants);

    ASSERT_EQ(
        pick_schedule_variant(
            variants,
            create_evaluation_result(
                {{WEIGHTLESS_VARIANT_A.main_schedule_id, ov::CompatibilityCheck::NOT_APPLICABLE},
                 {WEIGHTLESS_VARIANT_B.main_schedule_id, ov::CompatibilityCheck::SUPPORTED}}),
            listed_section_ids),
        size_t{1});
}

TEST_F(ScheduleVariantsTest, PickTheFirstUndeterminedVariant) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    const std::unordered_set<SectionID> listed_section_ids = list_sections(variants);

    ASSERT_EQ(
        pick_schedule_variant(
            variants,
            create_evaluation_result(
                {{WEIGHTLESS_VARIANT_A.main_schedule_id, ov::CompatibilityCheck::UNSUPPORTED},
                 {WEIGHTLESS_VARIANT_B.main_schedule_id, ov::CompatibilityCheck::NOT_APPLICABLE}}),
            listed_section_ids),
        size_t{1});
    ASSERT_EQ(pick_schedule_variant(variants, create_evaluation_result({}), listed_section_ids), size_t{0});
}

TEST_F(ScheduleVariantsTest, PickNoVariant) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};

    // All evaluated as unsupported
    ASSERT_FALSE(pick_schedule_variant(variants,
                                       create_evaluation_result(
                                           {{WEIGHTLESS_VARIANT_A.main_schedule_id, ov::CompatibilityCheck::UNSUPPORTED},
                                            {WEIGHTLESS_VARIANT_B.main_schedule_id, ov::CompatibilityCheck::UNSUPPORTED}}),
                                       list_sections(variants))
                     .has_value());

    // Supported, but not listed by the blob
    ASSERT_FALSE(pick_schedule_variant(variants,
                                       create_evaluation_result({{WEIGHTLESS_VARIANT_A.main_schedule_id,
                                                                  ov::CompatibilityCheck::SUPPORTED}}),
                                       list_sections({}))
                     .has_value());
}

/**
 * @brief A supported variant whose main schedule is not listed by the blob cannot be picked. The next variant that is
 * listed and has not been evaluated as unsupported is picked instead.
 */
TEST_F(ScheduleVariantsTest, PickListedVariantOverSupportedUnlistedOne) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};

    ASSERT_EQ(pick_schedule_variant(variants,
                                    create_evaluation_result({{WEIGHTLESS_VARIANT_A.main_schedule_id,
                                                               ov::CompatibilityCheck::SUPPORTED}}),
                                    list_sections({WEIGHTLESS_VARIANT_B})),
              size_t{1});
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

    const RuntimeRequirementsEvaluationResult evaluation_result = runtime_requirements.check_compatibility(
        {},
        {{SectionTypeCode::ELF_MAIN_SCHEDULE, std::make_shared<MockInstanceEvaluator>()}});
    ASSERT_EQ(evaluation_result.final_result, ov::CompatibilityCheck::SUPPORTED);
    // The last variant is not evaluated
    ASSERT_FALSE(evaluation_result.instance_evaluations.contains(variant_c.main_schedule_id));

    ASSERT_EQ(find_schedule_variants(runtime_requirements.get_cre()), variants);
    ASSERT_EQ(pick_schedule_variant(variants, evaluation_result, list_sections(variants)), size_t{1});
}

TEST_F(ScheduleVariantsTest, SectionsOfOtherVariants) {
    const ScheduleVariant variant_c{SectionID(5), SectionID(4)};
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B, variant_c};

    const std::unordered_set<SectionID> expected{WEIGHTLESS_VARIANT_A.main_schedule_id,
                                                 WEIGHTLESS_VARIANT_A.init_schedules_id.value(),
                                                 variant_c.main_schedule_id,
                                                 variant_c.init_schedules_id.value()};
    ASSERT_EQ(get_sections_of_other_schedule_variants(variants, 1), expected);

    const std::vector<ScheduleVariant> weightful_variants{WEIGHTFUL_VARIANT_A, WEIGHTFUL_VARIANT_B};
    ASSERT_EQ(get_sections_of_other_schedule_variants(weightful_variants, 0),
              std::unordered_set<SectionID>{WEIGHTFUL_VARIANT_B.main_schedule_id});

    OV_EXPECT_THROW(get_sections_of_other_schedule_variants(variants, 3), ov::Exception, _);
}

/**
 * @brief A section named by the kept variant is never skipped, even if another variant names it as well.
 */
TEST_F(ScheduleVariantsTest, SectionsOfOtherVariantsSharingInitSchedules) {
    const ScheduleVariant variant_sharing_init{SectionID(3), WEIGHTLESS_VARIANT_A.init_schedules_id};
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, variant_sharing_init};

    ASSERT_EQ(get_sections_of_other_schedule_variants(variants, 0),
              std::unordered_set<SectionID>{variant_sharing_init.main_schedule_id});
}

TEST_F(ScheduleVariantsTest, VerifyVariant) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    HSMSectionsRegistry registry = create_registry({WEIGHTLESS_VARIANT_B});
    registry.register_section(std::make_shared<MockSection>());

    OV_ASSERT_NO_THROW(verify_schedule_variant(registry, variants, 1));
}

TEST_F(ScheduleVariantsTest, VerifyMissingVariant) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};

    // The main schedule could not be decoded
    OV_EXPECT_THROW(verify_schedule_variant(create_registry({}), variants, 1), ov::Exception, _);

    // The init schedules could not be decoded
    HSMSectionsRegistry registry;
    registry.register_section(create_main_schedule_section(), WEIGHTLESS_VARIANT_B.main_schedule_id);
    OV_EXPECT_THROW(verify_schedule_variant(registry, variants, 1), ov::Exception, _);

    OV_EXPECT_THROW(verify_schedule_variant(create_registry(variants), variants, 2), ov::Exception, _);
}

/**
 * @brief The sections of the variants that are not picked should not have been parsed.
 */
TEST_F(ScheduleVariantsTest, VerifyVariantAlongsideOtherVariant) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    OV_EXPECT_THROW(verify_schedule_variant(create_registry(variants), variants, 1), ov::Exception, _);
}
