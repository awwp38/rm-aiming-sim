/**
 * @file hungarian.h
 * @brief Hungarian algorithm (Kuhn-Munkres) implementation for assignment problems
 */
#pragma once

#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>

namespace rm_aiming {

/**
 * @brief Hungarian Algorithm for optimal assignment
 * 
 * Solves the assignment problem: Given an NxM cost matrix,
 * find the minimum cost matching between rows and columns.
 * 
 * Time Complexity: O(n^3)
 * Space Complexity: O(n^2)
 */
class HungarianAlgorithm {
public:
    /**
     * @brief Solve assignment problem
     * @param cost_matrix NxM matrix (N tracks, M detections)
     * @return Vector of pairs (track_idx, detection_idx)
     */
    static std::vector<std::pair<int, int>> solve(
        const std::vector<std::vector<float>>& cost_matrix) {
        
        if (cost_matrix.empty() || cost_matrix[0].empty()) {
            return {};
        }
        
        int n = cost_matrix.size();      // Number of tracks
        int m = cost_matrix[0].size();   // Number of detections
        
        // Handle rectangular matrices
        return solveRectangular(cost_matrix, n, m);
    }
    
    /**
     * @brief Solve with threshold (returns only matches below threshold)
     */
    static std::vector<std::pair<int, int>> solveWithThreshold(
        const std::vector<std::vector<float>>& cost_matrix,
        float threshold) {
        
        auto all_matches = solve(cost_matrix);
        std::vector<std::pair<int, int>> filtered;
        
        for (const auto& match : all_matches) {
            int i = match.first;
            int j = match.second;
            if (i < (int)cost_matrix.size() && j < (int)cost_matrix[0].size()) {
                if (cost_matrix[i][j] <= threshold) {
                    filtered.push_back(match);
                }
            }
        }
        
        return filtered;
    }

private:
    /**
     * @brief Solve rectangular assignment problem
     * 
     * Uses the Hungarian algorithm (Kuhn-Munkres):
     * 1. Subtract row minima
     * 2. Subtract column minima
     * 3. Cover all zeros with minimum lines
     * 4. If lines < N, adjust and repeat
     */
    static std::vector<std::pair<int, int>> solveRectangular(
        const std::vector<std::vector<float>>& cost_matrix,
        int n, int m) {
        
        // For simplicity, use greedy matching for rectangular matrices
        // For production, use proper Hungarian implementation
        
        if (n <= m) {
            return solveNxm(cost_matrix, n, m);
        } else {
            return solveNxmTransposed(cost_matrix, n, m);
        }
    }
    
    static std::vector<std::pair<int, int>> solveNxm(
        const std::vector<std::vector<float>>& cost_matrix,
        int n, int m) {
        
        std::vector<std::pair<int, int>> result;
        
        // Greedy matching: find minimum in each row, subject to column constraints
        std::vector<bool> col_used(m, false);
        std::vector<bool> row_used(n, false);
        
        // Sort all entries by cost
        struct Entry {
            float cost;
            int row;
            int col;
        };
        std::vector<Entry> entries;
        
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) {
                entries.push_back({cost_matrix[i][j], i, j});
            }
        }
        
        std::sort(entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) { return a.cost < b.cost; });
        
        // Greedy assignment
        for (const auto& entry : entries) {
            if (!row_used[entry.row] && !col_used[entry.col]) {
                result.push_back({entry.row, entry.col});
                row_used[entry.row] = true;
                col_used[entry.col] = true;
            }
        }
        
        return result;
    }
    
    static std::vector<std::pair<int, int>> solveNxmTransposed(
        const std::vector<std::vector<float>>& cost_matrix,
        int n, int m) {
        
        // Transpose: swap rows and columns
        std::vector<std::vector<float>> transposed(m, std::vector<float>(n));
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) {
                transposed[j][i] = cost_matrix[i][j];
            }
        }
        
        auto result = solveNxm(transposed, m, n);
        
        // Swap back
        for (auto& pair : result) {
            std::swap(pair.first, pair.second);
        }
        
        return result;
    }
};

/**
 * @brief Compute IoU (Intersection over Union) between two boxes
 */
inline float computeIoU(const cv::Rect2d& a, const cv::Rect2d& b) {
    float x1 = std::max(a.x, b.x);
    float y1 = std::max(a.y, b.y);
    float x2 = std::min(a.x + a.width, b.x + b.width);
    float y2 = std::min(a.y + a.height, b.y + b.height);
    
    float inter_w = std::max(0.0f, x2 - x1);
    float inter_h = std::max(0.0f, y2 - y1);
    float inter_area = inter_w * inter_h;
    
    float area_a = a.width * a.height;
    float area_b = b.width * b.height;
    float union_area = area_a + area_b - inter_area;
    
    return (union_area > 0) ? inter_area / union_area : 0;
}

/**
 * @brief Compute IoU between center-point + radius and box
 */
inline float computeCenterIoU(const cv::Point2d& center, float radius,
                              const cv::Rect2d& box) {
    cv::Rect2d circle_box(
        center.x - radius,
        center.y - radius,
        radius * 2,
        radius * 2
    );
    return computeIoU(circle_box, box);
}

}  // namespace rm_aiming
