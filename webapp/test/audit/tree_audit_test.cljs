(ns audit.tree-audit-test
  "Unit and round-trip tests for Three.js split question & judgment auditing."
  (:require [audit.fixture :as fixture]
            [audit.nav-select :as nav]
            [audit.tree-audit-state :as tas]
            [cljs.reader :as reader]
            [cljs.test :refer [deftest is testing]]))

(def iter1 (nth (:iterations fixture/fallback-data) 1))

(deftest schema-and-node-resolution-test
  (testing "resolves schema for split nodes and nil for leaf nodes"
    (let [root (tas/resolve-selected-node iter1 nil)
          leaf (tas/resolve-selected-node iter1 {:id 1})]
      (is (= 0 (:id root)))
      (is (= "ch_anger_vs_clean" (:name (tas/schema-for-node iter1 root))))
      (is (= 1 (:id leaf)))
      (is (nil? (tas/schema-for-node iter1 leaf))))))

(deftest ancestor-chain-test
  (testing "walks root-to-leaf chain in order with exact branch tags"
    (let [chain (tas/ancestor-chain iter1 4)]
      (is (= [0 2 4] (mapv (comp :id :node) chain)))
      (is (= [:right :right :target] (mapv :branch chain)))
      (is (string? (get-in chain [1 :schema :policy_question]))))))

(deftest node-selector-options-test
  (testing "groups splits and leaves and triggers select mode when >5 nodes"
    (let [opts (tas/node-selector-options iter1)
          flat (nav/flatten-options opts)]
      (is (= 2 (count opts)))
      (is (= 5 (count flat)))
      (is (= #{0 1 2 3 4} (set (map first flat)))))))

(deftest points-routing-and-filter-test
  (testing "computes margins, branches, errors, and slice sorting"
    (let [node2 (tas/resolve-selected-node iter1 {:id 2})
          sum (tas/split-audit-summary
               fixture/fallback-data 1 iter1 node2
               (first (:audit_points fixture/fallback-data)))
          pts (:points sum)]
      (is (pos? (:n-reaching sum)))
      (is (= (:n-reaching sum) (+ (:left-count sum) (:right-count sum))))
      (is (some? (:active-entry sum)))
      (is (every? :error? (tas/filter-node-points pts :errors)))
      (is (every? #(= :left (:branch %))
                  (tas/filter-node-points pts :left)))
      (is (every? #(= :right (:branch %))
                  (tas/filter-node-points pts :right)))
      (let [b (tas/filter-node-points pts :boundary)]
        (is (= (sort (map :abs-margin b)) (map :abs-margin b)))))))

(deftest review-store-and-summary-test
  (testing "stores, aggregates, and clears example and node verdicts"
    (let [k-ex (tas/example-review-key 1 0 102)
          k-nd (tas/node-review-key 1 0)
          k-o  (tas/node-review-key 0 0)
          r1 (-> {}
                 (tas/set-review k-ex {:kind :example :iter 1 :node-id 0
                                       :test-idx 102 :verdict :incorrect
                                       :note "Sarcasm missed"})
                 (tas/set-review k-nd {:kind :node :iter 1 :node-id 0
                                       :verdict :needs-revision :note "Too low"})
                 (tas/set-review k-o  {:kind :node :iter 0 :node-id 0
                                       :verdict :correct :note "Fine"}))
          s1 (tas/review-summary r1 1)
          s2 (tas/review-summary (tas/clear-review r1 k-ex) 1)]
      (is (= 2 (:total s1)))
      (is (= 1 (:incorrect s1)))
      (is (= 1 (:ambiguous s1)))
      (is (= {0 :needs-revision} (:node-verdicts s1)))
      (is (= 1 (:total s2))))))

(deftest format-reviews-edn-roundtrip-test
  (testing "round-trips quotes, backslashes, and newlines via read-string"
    (let [reviews {(tas/example-review-key 1 2 102)
                   {:kind :example :iter 1 :node-id 2 :test-idx 102
                    :feature "hostile_personal_attack"
                    :question "Is there a hostile \"personal\" attack?"
                    :score 0.42 :threshold 0.35 :branch :right :y-true 0
                    :verdict :incorrect
                    :note "Line 1\nLine 2 \\ \"quoted\""
                    :updated-at "2026-12-19T10:00:00Z"}}
          edn-str (tas/format-reviews-edn reviews)
          parsed (reader/read-string edn-str)]
      (is (vector? parsed))
      (is (= 1 (count parsed)))
      (is (= :incorrect (:review/verdict (first parsed))))
      (is (= "Line 1\nLine 2 \\ \"quoted\"" (:review/note (first parsed))))
      (is (= [] (reader/read-string (tas/format-reviews-edn {})))))))
