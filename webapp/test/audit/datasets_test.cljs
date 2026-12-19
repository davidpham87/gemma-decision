(ns audit.datasets-test
  "Unit and round-trip invariant tests for audit.datasets-state helpers."
  (:require [audit.datasets-state :as ds]
            [cljs.reader :as reader]
            [cljs.test :refer [deftest is testing]]))

(def sample-datasets
  [{:id "jigsaw" :name "Jigsaw Toxic" :aliases ["jigsaw-toxic"]
    :status "trained-embedded" :domain "trust-safety" :modality "text-only"
    :n_rows 159571 :task_schema "6-label" :license "CC0"
    :caveats ["Long comments"]
    :embeddings [{:path "data/jigsaw/emb.npz" :bytes 30762732}]
    :projections {:full {:n_rows 159571 :cpu_sec 1156311.6 :t4_sec 2098.7
                         :a100_5x_sec 419.7 :a100_8x_sec 262.3
                         :basis "measured"}
                  :sample_10k {:n_rows 10000 :cpu_sec 72463.8 :t4_sec 129.7
                               :a100_5x_sec 25.9 :a100_8x_sec 16.2
                               :basis "projected"}}}
   {:id "QCRI/CrisisMMD" :name "CrisisMMD" :aliases ["crisis-mmd"]
    :status "ready-image-text" :domain "crisis" :modality "image+text"
    :n_rows 39700 :task_schema "3-subset" :license "CC-BY-NC-SA-4.0"
    :caveats ["Non-commercial"] :embeddings []
    :projections {:full {:n_rows 39700 :cpu_sec 120000.0 :t4_sec 2100.0
                         :a100_5x_sec 420.0 :a100_8x_sec 262.5
                         :basis "projected"}}}
   {:id "medic" :name "MEDIC" :aliases []
    :status "ready-image-only" :domain "crisis" :modality "image-only"
    :n_rows 71198 :task_schema "multi-task" :license "CC-BY-NC-SA-4.0"
    :caveats [] :embeddings []
    :projections {:full {:n_rows 71198 :cpu_sec 175000.0 :t4_sec 3600.0
                         :a100_5x_sec 720.0 :a100_8x_sec 450.0
                         :basis "projected"}}}
   {:id "asvspoof5" :name "ASVspoof 5" :aliases ["asv5"]
    :status "needs-wrapper-audio" :domain "misinfo-fraud" :modality "audio-only"
    :n_rows 50000 :task_schema "binary" :license "ODC-By"
    :caveats ["Needs audio wrapper"] :embeddings []
    :projections {:full {:n_rows 50000 :cpu_sec nil :t4_sec nil
                         :a100_5x_sec nil :a100_8x_sec nil
                         :basis "projected"}}}
   {:id "fakenewsnet" :name "FakeNewsNet" :aliases []
    :status "excluded-trap" :domain "misinfo-fraud" :modality "image+text"
    :n_rows nil :task_schema "binary" :license "Unknown"
    :caveats ["Severe tweet-ID rot"] :embeddings []
    :projections {:full {:n_rows nil :cpu_sec nil :t4_sec nil
                         :a100_5x_sec nil :a100_8x_sec nil
                         :basis "projected"}}}])

(def sample-examples
  {:jigsaw [{:id "e1" :source "local-repo" :text "Clean sample"}]
   :QCRI/CrisisMMD [{:id "e2" :source "hf-api" :text "Earthquake update"}]})

(deftest format-duration-test
  (testing "formats nil, negative, invalid, and all time magnitude units"
    (is (= "—" (ds/format-duration nil)))
    (is (= "—" (ds/format-duration -1)))
    (is (= "—" (ds/format-duration js/NaN)))
    (is (= "0.0s" (ds/format-duration 0)))
    (is (= "1.4s" (ds/format-duration 1.4)))
    (is (= "9.2m" (ds/format-duration 552)))
    (is (= "8.7h" (ds/format-duration (* 8.7 3600))))
    (is (= "13.4d" (ds/format-duration (* 13.4 86400))))))

(deftest format-bytes-test
  (testing "formats byte counts cleanly across B, KB, MB, and GB"
    (is (= "—" (ds/format-bytes nil)))
    (is (= "—" (ds/format-bytes -5)))
    (is (= "512 B" (ds/format-bytes 512)))
    (is (= "29.6 KB" (ds/format-bytes (* 29.6 1024))))
    (is (= "24.4 MB" (ds/format-bytes (* 24.4 1024 1024))))
    (is (= "1.50 GB" (ds/format-bytes (* 1.5 1024 1024 1024))))))

(deftest format-rate-and-int-test
  (testing "formats throughput rates and integer separators"
    (is (= "—" (ds/format-rate nil)))
    (is (= "1.52/s" (ds/format-rate 1.525)))
    (is (= "1.54/s" (ds/format-rate 1.537)))
    (is (= "19.8/s" (ds/format-rate 19.79)))
    (is (= "445/s" (ds/format-rate 445.0)))
    (is (= "—" (ds/format-int nil)))
    (is (= "159,571" (ds/format-int 159571)))))

(deftest filter-datasets-test
  (testing "filters by status, needs-wrapper rollup, domain, modality, query"
    (is (= 5 (count (ds/filter-datasets sample-datasets {}))))
    (is (= ["asvspoof5"]
           (mapv :id (ds/filter-datasets sample-datasets
                                         {:status "needs-wrapper"}))))
    (is (= ["QCRI/CrisisMMD" "medic"]
           (mapv :id (ds/filter-datasets sample-datasets
                                         {:domain "crisis"}))))
    (is (= ["jigsaw"]
           (mapv :id (ds/filter-datasets sample-datasets
                                         {:query "emb.npz"}))))
    (is (= ["fakenewsnet"]
           (mapv :id (ds/filter-datasets sample-datasets
                                         {:query "tweet-id rot"}))))
    (is (= ["QCRI/CrisisMMD"]
           (mapv :id (ds/filter-datasets sample-datasets
                                         {:modality "image+text"
                                          :status "ready-image-text"}))))))

(deftest sort-datasets-test
  (testing "sorts by status, rows, t4, cpu, name, and embeddings"
    (is (= ["jigsaw" "QCRI/CrisisMMD" "medic" "asvspoof5" "fakenewsnet"]
           (mapv :id (ds/sort-datasets sample-datasets :status))))
    (is (= "jigsaw"
           (:id (first (ds/sort-datasets sample-datasets :rows)))))
    (is (= "jigsaw"
           (:id (first (ds/sort-datasets sample-datasets :embeddings)))))
    (is (= "asvspoof5"
           (:id (first (ds/sort-datasets sample-datasets :name)))))
    (is (= "jigsaw"
           (:id (first (ds/sort-datasets sample-datasets :t4 :full)))))
    (is (= "jigsaw"
           (:id (first (ds/sort-datasets sample-datasets :t4 :sample_10k)))))
    (is (= "QCRI/CrisisMMD"
           (:id (first (ds/sort-datasets sample-datasets :cpu :full)))))))

(deftest catalog-kpis-test
  (testing "aggregates status counts, committed bytes, and embedded rows"
    (let [k (ds/catalog-kpis sample-datasets)]
      (is (= 5 (:total k)))
      (is (= 1 (:trained-embedded k)))
      (is (= 1 (:ready-image-text k)))
      (is (= 1 (:ready-image-only k)))
      (is (= 1 (:needs-wrapper k)))
      (is (= 1 (:excluded-trap k)))
      (is (= 30762732.0 (:total-emb-bytes k)))
      (is (= 159571.0 (:total-emb-rows k))))))

(deftest format-comment-edn-roundtrip-test
  (testing "escapes quotes, backslashes, newlines, tabs and parses back as EDN"
    (let [raw-body "Line 1 with \"quotes\" & \\path\\\nLine 2\tindented"
          edn-str (ds/format-comment-edn
                   {:id "c-\"1\""
                    :author "Alice \\ Reviewer"
                    :created-at "2026-12-19"
                    :body raw-body
                    :tags "License Check, :Rot-Risk, caveat"})
          parsed (reader/read-string edn-str)]
      (is (= "c-\"1\"" (:comment/id parsed)))
      (is (= "Alice \\ Reviewer" (:comment/author parsed)))
      (is (= raw-body (:comment/body parsed)))
      (is (= [:license-check :rot-risk :caveat] (:comment/tags parsed))))))

(deftest examples-lookup-and-filter-test
  (testing "handles string/keyword keys including namespaced repo IDs"
    (is (= 1 (count (ds/examples-for-dataset sample-examples "jigsaw"))))
    (is (= 1 (count (ds/examples-for-dataset sample-examples
                                             "QCRI/CrisisMMD"))))
    (is (= ["QCRI/CrisisMMD"]
           (mapv :id (ds/filter-examples-datasets sample-datasets
                                                  sample-examples
                                                  {:modality "image+text"}))))
    (is (= ["jigsaw" "QCRI/CrisisMMD"]
           (mapv :id (ds/filter-examples-datasets sample-datasets
                                                  sample-examples
                                                  {}))))))

(deftest projection-ordering-invariant-test
  (testing "measured/projected runtimes obey a100_8x <= a100_5x <= t4 <= cpu"
    (doseq [item sample-datasets
            mode [:full :sample_10k]
            :let [p (ds/projection-for item mode)]
            :when (and (number? (:cpu_sec p)) (number? (:t4_sec p))
                       (number? (:a100_5x_sec p)) (number? (:a100_8x_sec p)))]
      (is (<= (:a100_8x_sec p) (:a100_5x_sec p)))
      (is (<= (:a100_5x_sec p) (:t4_sec p)))
      (is (<= (:t4_sec p) (:cpu_sec p))))))

(deftest human-label-polish-test
  (testing "formats acronyms and compound tokens cleanly"
    (is (= "General MM" (ds/human-label "general-mm")))
    (is (= "Image + Text" (ds/human-label "image+text")))
    (is (= "URL + HTML" (ds/human-label "url+html")))
    (is (= "Video + Audio + Text" (ds/human-label "video+audio+text")))
    (is (= "Trust & Safety" (ds/human-label "trust-safety")))
    (is (= "Misinfo & Fraud" (ds/human-label "misinfo-fraud")))
    (is (= "—" (ds/human-label nil)))))

(deftest comment-and-multitoken-search-test
  (testing "matches comment bodies/tags, human labels, and out-of-order tokens"
    (let [with-cmt (assoc-in sample-datasets [0 :comments]
                             [{:author "reviewer"
                               :body "Checked leading silence"
                               :tags [:shortcut-trap]}])]
      (is (= ["jigsaw"]
             (mapv :id (ds/filter-datasets
                        with-cmt {:query "silence checked"}))))
      (is (= ["jigsaw"]
             (mapv :id (ds/filter-datasets with-cmt {:query "shortcut-trap"}))))
      (is (= ["medic"]
             (mapv :id (ds/filter-datasets with-cmt {:query "image-only"})))))))

(deftest prev-next-id-test
  (testing "returns bounded prev/next neighbors and handles missing IDs"
    (let [ids ["a" "b" "c"]]
      (is (= {:prev nil :next "b" :index 0 :total 3} (ds/prev-next-id ids "a")))
      (is (= {:prev "a" :next "c" :index 1 :total 3} (ds/prev-next-id ids "b")))
      (is (= {:prev "b" :next nil :index 2 :total 3} (ds/prev-next-id ids "c")))
      (is (= {:prev nil :next nil :index nil :total 3}
             (ds/prev-next-id ids "zzz"))))))

(deftest resolve-examples-shown-test
  (testing "never leaks filtered-out focused dataset cards"
    (let [matching [(first sample-datasets)]
          ok (ds/resolve-examples-shown matching "jigsaw")
          stale (ds/resolve-examples-shown matching "QCRI/CrisisMMD")
          none (ds/resolve-examples-shown matching nil)]
      (is (= ["jigsaw"] (mapv :id (:shown ok))))
      (is (false? (:stale? ok)))
      (is (= "jigsaw" (:effective-id ok)))
      (is (= ["jigsaw"] (mapv :id (:shown stale))))
      (is (true? (:stale? stale)))
      (is (nil? (:effective-id stale)))
      (is (false? (:stale? none))))))

(deftest evaluator-dataset-and-filter-helpers-test
  (testing "identifies 6 overlapping evaluator IDs, active filters, and counts"
    (doseq [id ["ag_news" "banking77" "goemotions"
                "jigsaw" "scienceqa_mm" "sst2"]]
      (is (true? (ds/evaluator-dataset? id))))
    (is (false? (ds/evaluator-dataset? "mmsd2")))
    (is (false? (ds/evaluator-dataset? nil)))
    (is (false? (ds/filters-active? ds/default-datasets-filters)))
    (is (true? (ds/filters-active? (assoc ds/default-datasets-filters
                                          :query "jigsaw"))))
    (let [opts (into {} (ds/status-options-with-counts sample-datasets))]
      (is (= "Needs Wrapper (All) (1)" (get opts "needs-wrapper")))
      (is (= "Needs Wrapper · Audio (1)" (get opts "needs-wrapper-audio")))
      (is (= "Needs Wrapper · Video (0)" (get opts "needs-wrapper-video"))))))
