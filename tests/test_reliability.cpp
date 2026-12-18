#include "vectordb/engine/database.hpp"
#include "vectordb/index/flat_index.hpp"
#include "vectordb/index/hnsw_index.hpp"
#include "vectordb/core/distance.hpp"
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <unordered_set>

#define REL_ASSERT(cond) do { \
    if (!(cond)) { \
        std::cerr << "[ASSERTION FAILED] " << #cond << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        std::exit(1); \
    } \
} while (0)

using namespace vectordb;

static Vector make_unit_vec(std::initializer_list<float> vals) {
    Vector v(vals);
    l2_normalize(v);
    return v;
}

void test_wal_insert_delete_clear_recovery() {
    const std::string dir = "./test_rel_wal_ops";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    // Phase 1: Insert, update, delete on HNSW + metadata, then drop without snapshot
    {
        DatabaseConfig cfg;
        cfg.data_dir = dir;
        cfg.enable_wal = true;
        Database db(cfg);

        CollectionConfig c_cfg;
        c_cfg.name = "articles";
        c_cfg.dimension = 4;
        c_cfg.metric = DistanceMetric::COSINE;
        c_cfg.index_type = IndexType::HNSW;
        REL_ASSERT(db.create_collection(c_cfg));

        Metadata m1, m2, m3;
        m1.set_string("topic", "ai");
        m1.set_int("year", 2024);
        m2.set_string("topic", "sports");
        m2.set_int("year", 2022);
        m3.set_string("topic", "ai");
        m3.set_int("year", 2025);

        db.insert_vector("articles", 1, make_unit_vec({1.0f, 0.0f, 0.0f, 0.0f}), "Neural nets", m1);
        db.insert_vector("articles", 2, make_unit_vec({0.0f, 1.0f, 0.0f, 0.0f}), "Football", m2);
        db.insert_vector("articles", 3, make_unit_vec({0.9f, 0.2f, 0.0f, 0.0f}), "Transformers", m3);

        // Update ID 1 in-place and delete ID 2
        db.insert_vector("articles", 1, make_unit_vec({0.8f, 0.6f, 0.0f, 0.0f}), "Neural nets v2", m1);
        REL_ASSERT(db.delete_vector("articles", 2));
        REL_ASSERT(!db.delete_vector("articles", 999));
    }

    // Phase 2: Recover from WAL and verify state + filtered search
    {
        DatabaseConfig cfg;
        cfg.data_dir = dir;
        cfg.enable_wal = true;
        Database db(cfg);

        CollectionConfig c_cfg;
        c_cfg.name = "articles";
        c_cfg.dimension = 4;
        c_cfg.metric = DistanceMetric::COSINE;
        c_cfg.index_type = IndexType::HNSW;
        REL_ASSERT(db.create_collection(c_cfg));

        auto coll = db.get_collection("articles");
        REL_ASSERT(coll != nullptr);
        REL_ASSERT(coll->size() == 2);
        REL_ASSERT(coll->contains(1));
        REL_ASSERT(!coll->contains(2));
        REL_ASSERT(coll->contains(3));

        auto d1 = coll->get(1);
        REL_ASSERT(d1.has_value());
        REL_ASSERT(d1->payload == "Neural nets v2");
        REL_ASSERT(d1->metadata.get_int("year").value() == 2024);

        auto f = filter::all_of({
            filter::eq("topic", std::string("ai")),
            filter::gte("year", 2025)
        });
        auto res = db.search_vector("articles", make_unit_vec({1.0f, 0.0f, 0.0f, 0.0f}), 5, f);
        REL_ASSERT(res.size() == 1);
        REL_ASSERT(res[0].id == 3);

        // Clear collection and insert one new record
        db.clear_collection("articles");
        Metadata m_post;
        m_post.set_string("topic", "systems");
        db.insert_vector("articles", 10, make_unit_vec({0.0f, 0.0f, 1.0f, 0.0f}), "Post-clear doc", m_post);
    }

    // Phase 3: Recover after CLEAR + INSERT
    {
        DatabaseConfig cfg;
        cfg.data_dir = dir;
        cfg.enable_wal = true;
        Database db(cfg);

        CollectionConfig c_cfg;
        c_cfg.name = "articles";
        c_cfg.dimension = 4;
        c_cfg.metric = DistanceMetric::COSINE;
        c_cfg.index_type = IndexType::HNSW;
        REL_ASSERT(db.create_collection(c_cfg));

        auto coll = db.get_collection("articles");
        REL_ASSERT(coll->size() == 1);
        REL_ASSERT(!coll->contains(1));
        REL_ASSERT(!coll->contains(3));
        REL_ASSERT(coll->contains(10));
        REL_ASSERT(coll->get(10)->payload == "Post-clear doc");
    }

    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_wal_insert_delete_clear_recovery\n";
}

void test_wal_truncated_tail_recovery() {
    const std::string dir = "./test_rel_wal_corrupt";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    {
        DatabaseConfig cfg;
        cfg.data_dir = dir;
        cfg.enable_wal = true;
        Database db(cfg);

        CollectionConfig c_cfg;
        c_cfg.name = "logs";
        c_cfg.dimension = 3;
        c_cfg.metric = DistanceMetric::EUCLIDEAN;
        c_cfg.index_type = IndexType::FLAT;
        REL_ASSERT(db.create_collection(c_cfg));

        db.insert_vector("logs", 1, {1.0f, 0.0f, 0.0f}, "Committed 1");
        db.insert_vector("logs", 2, {0.0f, 1.0f, 0.0f}, "Committed 2");
    }

    // Append a simulated mid-write crash tail with bogus huge dimension
    {
        std::string wal_path = dir + "/logs.wal";
        std::ofstream corrupt(wal_path, std::ios::binary | std::ios::app);
        REL_ASSERT(corrupt.is_open());
        uint8_t op = static_cast<uint8_t>(WALOpType::INSERT);
        VectorId bad_id = 99;
        uint32_t bad_dim = 0xFFFFFFFFu;
        corrupt.write(reinterpret_cast<const char*>(&op), sizeof(op));
        corrupt.write(reinterpret_cast<const char*>(&bad_id), sizeof(bad_id));
        corrupt.write(reinterpret_cast<const char*>(&bad_dim), sizeof(bad_dim));
        corrupt.flush();
    }

    {
        DatabaseConfig cfg;
        cfg.data_dir = dir;
        cfg.enable_wal = true;
        Database db(cfg);

        CollectionConfig c_cfg;
        c_cfg.name = "logs";
        c_cfg.dimension = 3;
        c_cfg.metric = DistanceMetric::EUCLIDEAN;
        c_cfg.index_type = IndexType::FLAT;
        REL_ASSERT(db.create_collection(c_cfg));

        auto coll = db.get_collection("logs");
        REL_ASSERT(coll != nullptr);
        REL_ASSERT(coll->size() == 2);
        REL_ASSERT(coll->contains(1));
        REL_ASSERT(coll->contains(2));
        REL_ASSERT(!coll->contains(99));
    }

    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_wal_truncated_tail_recovery\n";
}

void test_snapshot_restoration_hnsw_and_flat() {
    const std::string dir = "./test_rel_snapshots";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    {
        DatabaseConfig cfg;
        cfg.data_dir = dir;
        cfg.enable_wal = true;
        Database db(cfg);

        CollectionConfig hnsw_cfg;
        hnsw_cfg.name = "hnsw_col";
        hnsw_cfg.dimension = 4;
        hnsw_cfg.metric = DistanceMetric::COSINE;
        hnsw_cfg.index_type = IndexType::HNSW;
        REL_ASSERT(db.create_collection(hnsw_cfg));

        CollectionConfig flat_cfg;
        flat_cfg.name = "flat_col";
        flat_cfg.dimension = 3;
        flat_cfg.metric = DistanceMetric::EUCLIDEAN;
        flat_cfg.index_type = IndexType::FLAT;
        REL_ASSERT(db.create_collection(flat_cfg));

        Metadata mh;
        mh.set_string("lang", "cpp");
        db.insert_vector("hnsw_col", 11, make_unit_vec({1.0f, 0.0f, 0.0f, 0.0f}), "HNSW doc 11", mh);
        db.insert_vector("hnsw_col", 12, make_unit_vec({0.0f, 1.0f, 0.0f, 0.0f}), "HNSW doc 12");

        Metadata mf;
        mf.set_bool("verified", true);
        db.insert_vector("flat_col", 21, {1.0f, 0.0f, 0.0f}, "Flat doc 21", mf);
        db.insert_vector("flat_col", 22, {0.0f, 5.0f, 0.0f}, "Flat doc 22");

        REL_ASSERT(db.save_all());
        REL_ASSERT(std::filesystem::exists(dir + "/hnsw_col.vdb"));
        REL_ASSERT(std::filesystem::exists(dir + "/flat_col.vdb"));
    }

    // Restore both collections via load_all()
    {
        DatabaseConfig cfg;
        cfg.data_dir = dir;
        cfg.enable_wal = true;
        Database db(cfg);

        REL_ASSERT(db.load_all());

        auto hnsw_col = db.get_collection("hnsw_col");
        auto flat_col = db.get_collection("flat_col");
        REL_ASSERT(hnsw_col != nullptr);
        REL_ASSERT(flat_col != nullptr);

        REL_ASSERT(hnsw_col->index_type() == IndexType::HNSW);
        REL_ASSERT(hnsw_col->dimension() == 4);
        REL_ASSERT(hnsw_col->metric() == DistanceMetric::COSINE);
        REL_ASSERT(hnsw_col->size() == 2);

        REL_ASSERT(flat_col->index_type() == IndexType::FLAT);
        REL_ASSERT(flat_col->dimension() == 3);
        REL_ASSERT(flat_col->metric() == DistanceMetric::EUCLIDEAN);
        REL_ASSERT(flat_col->size() == 2);

        auto h_res = db.search_vector("hnsw_col", make_unit_vec({0.95f, 0.05f, 0.0f, 0.0f}), 1,
                                      filter::eq("lang", std::string("cpp")));
        REL_ASSERT(h_res.size() == 1);
        REL_ASSERT(h_res[0].id == 11);
        REL_ASSERT(h_res[0].payload == "HNSW doc 11");

        auto f_res = db.search_vector("flat_col", {0.9f, 0.1f, 0.0f}, 1,
                                      filter::eq("verified", true));
        REL_ASSERT(f_res.size() == 1);
        REL_ASSERT(f_res[0].id == 21);
        REL_ASSERT(f_res[0].payload == "Flat doc 21");

        // Corrupt snapshot file should fail gracefully
        std::string bad_snap = dir + "/corrupt.vdb";
        {
            std::ofstream out(bad_snap, std::ios::binary);
            out << "NOT_A_VALID_VDB_SNAPSHOT";
        }
        REL_ASSERT(!hnsw_col->load_snapshot(bad_snap));
    }

    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_snapshot_restoration_hnsw_and_flat\n";
}

void test_snapshot_plus_wal_hybrid_recovery() {
    const std::string dir = "./test_rel_hybrid";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    {
        DatabaseConfig cfg;
        cfg.data_dir = dir;
        cfg.enable_wal = true;
        Database db(cfg);

        CollectionConfig c_cfg;
        c_cfg.name = "hybrid";
        c_cfg.dimension = 4;
        c_cfg.metric = DistanceMetric::COSINE;
        c_cfg.index_type = IndexType::HNSW;
        REL_ASSERT(db.create_collection(c_cfg));

        db.insert_vector("hybrid", 1, make_unit_vec({1.0f, 0.0f, 0.0f, 0.0f}), "Snap doc 1");
        db.insert_vector("hybrid", 2, make_unit_vec({0.0f, 1.0f, 0.0f, 0.0f}), "Snap doc 2");
        db.insert_vector("hybrid", 3, make_unit_vec({0.0f, 0.0f, 1.0f, 0.0f}), "Snap doc 3");

        // Checkpoint to .vdb and clear WAL
        REL_ASSERT(db.save_all());

        // Post-snapshot mutations (stored only in WAL, simulating crash before next snapshot)
        db.insert_vector("hybrid", 4, make_unit_vec({0.0f, 0.0f, 0.0f, 1.0f}), "WAL doc 4");
        REL_ASSERT(db.delete_vector("hybrid", 2));
    }

    // Restart with load_all(): must restore .vdb AND replay trailing .wal
    {
        DatabaseConfig cfg;
        cfg.data_dir = dir;
        cfg.enable_wal = true;
        Database db(cfg);

        REL_ASSERT(db.load_all());
        auto coll = db.get_collection("hybrid");
        REL_ASSERT(coll != nullptr);
        REL_ASSERT(coll->size() == 3);
        REL_ASSERT(coll->contains(1));
        REL_ASSERT(!coll->contains(2));
        REL_ASSERT(coll->contains(3));
        REL_ASSERT(coll->contains(4));
        REL_ASSERT(coll->get(4)->payload == "WAL doc 4");

        auto res = db.search_vector("hybrid", make_unit_vec({0.0f, 0.0f, 0.05f, 0.99f}), 1);
        REL_ASSERT(res.size() == 1);
        REL_ASSERT(res[0].id == 4);
    }

    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_snapshot_plus_wal_hybrid_recovery\n";
}

void test_ann_multi_metric_recall() {
    const size_t dim = 32;
    const size_t num_vectors = 500;
    const size_t num_queries = 30;
    const size_t top_k = 10;

    std::vector<DistanceMetric> metrics = {
        DistanceMetric::COSINE,
        DistanceMetric::EUCLIDEAN,
        DistanceMetric::DOT_PRODUCT
    };

    for (DistanceMetric metric : metrics) {
        FlatIndex flat(dim, metric);
        HNSWIndex::HNSWParams params;
        params.M = 16;
        params.ef_construction = 200;
        params.ef_search = 64;
        HNSWIndex hnsw(dim, metric, params);

        std::mt19937 rng(2026);
        std::normal_distribution<float> dist(0.0f, 1.0f);

        for (size_t i = 1; i <= num_vectors; ++i) {
            Vector v(dim);
            for (size_t d = 0; d < dim; ++d) v[d] = dist(rng);
            l2_normalize(v);
            flat.add(i, v);
            hnsw.add(i, v);
        }

        size_t total_hits = 0;
        for (size_t q = 0; q < num_queries; ++q) {
            Vector query(dim);
            for (size_t d = 0; d < dim; ++d) query[d] = dist(rng);
            l2_normalize(query);

            auto gt = flat.search(query, top_k);
            auto ann = hnsw.search(query, top_k);

            std::unordered_set<VectorId> gt_ids;
            for (const auto& r : gt) gt_ids.insert(r.id);
            for (const auto& r : ann) {
                if (gt_ids.find(r.id) != gt_ids.end()) ++total_hits;
            }
        }

        double recall = static_cast<double>(total_hits) / static_cast<double>(num_queries * top_k);
        std::cout << "  Metric " << distance_metric_to_string(metric)
                  << " Recall@" << top_k << ": " << (recall * 100.0) << "%\n";
        REL_ASSERT(recall >= 0.90);
    }

    std::cout << "[PASS] test_ann_multi_metric_recall\n";
}

void test_ann_delete_entrypoint_and_filters() {
    HNSWIndex hnsw(4, DistanceMetric::COSINE);

    // Insert 20 vectors; node 1 starts as enter_point_
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (VectorId id = 1; id <= 20; ++id) {
        Vector v(4);
        for (size_t d = 0; d < 4; ++d) v[d] = dist(rng);
        l2_normalize(v);
        hnsw.add(id, v);
    }

    // Remove initial entry point and several early nodes
    for (VectorId id = 1; id <= 5; ++id) {
        REL_ASSERT(hnsw.remove(id));
    }
    REL_ASSERT(hnsw.size() == 15);

    auto res = hnsw.search(make_unit_vec({1.0f, 0.0f, 0.0f, 0.0f}), 5);
    REL_ASSERT(res.size() == 5);
    for (const auto& r : res) {
        REL_ASSERT(r.id > 5);
    }

    // Remove all remaining nodes and verify empty search works cleanly
    for (VectorId id = 6; id <= 20; ++id) {
        REL_ASSERT(hnsw.remove(id));
    }
    REL_ASSERT(hnsw.size() == 0);
    REL_ASSERT(hnsw.search(make_unit_vec({1.0f, 0.0f, 0.0f, 0.0f}), 5).empty());

    // Re-insert after full delete and verify recovery
    hnsw.add(100, make_unit_vec({0.0f, 1.0f, 0.0f, 0.0f}));
    auto after_reinsert = hnsw.search(make_unit_vec({0.0f, 1.0f, 0.0f, 0.0f}), 1);
    REL_ASSERT(after_reinsert.size() == 1);
    REL_ASSERT(after_reinsert[0].id == 100);

    std::cout << "[PASS] test_ann_delete_entrypoint_and_filters\n";
}

int main() {
    try {
        std::cout << "--- Running Reliability, Recovery & ANN Correctness Tests ---\n";
        test_wal_insert_delete_clear_recovery();
        test_wal_truncated_tail_recovery();
        test_snapshot_restoration_hnsw_and_flat();
        test_snapshot_plus_wal_hybrid_recovery();
        test_ann_multi_metric_recall();
        test_ann_delete_entrypoint_and_filters();
        std::cout << "All Reliability, Recovery & ANN tests passed successfully!\n";
    } catch (const std::exception& ex) {
        std::cerr << "EXCEPTION: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
