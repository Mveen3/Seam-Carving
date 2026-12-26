#include <iostream>
#include <string>
#include <filesystem>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;
namespace fs = std::filesystem;     // Alias for filesystem namespace std::filesystem



// Print in-place progress 
static void progress(int done, int total) {
    if (total == 0) return;
    int percent = (100.0 * done) / total;
    cout << "\rProgress: " << percent << "%" << flush;
    if (done == total) cout << endl;
}

// Compute dual-gradient energy for img BGR
static void compute_energy(const cv::Mat &img, float **E) {
    const int H = img.rows;
    const int W = img.cols;
    const int C = img.channels(); // should be 3
    const unsigned char *data = img.data;
    const float borderEnergy = 1000.0f;

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (x == 0 || x == W - 1 || y == 0 || y == H - 1) {
                E[y][x] = borderEnergy;  
                continue;
            }
            float dx2 = 0.0f;
            float dy2 = 0.0f;
            int xLeft = x - 1, xRight = x + 1, yUp = y - 1, yDown = y + 1;
            for (int c = 0; c < C; ++c) {
                int val_L = data[(y * W + xLeft) * C + c];  // Left pixel value
                int val_R = data[(y * W + xRight) * C + c]; // Right pixel value
                int val_U = data[(yUp * W + x) * C + c];    // Up pixel value
                int val_D = data[(yDown * W + x) * C + c];  // Down pixel value
                float dx = float(val_R - val_L);
                float dy = float(val_D - val_U);
                dx2 += dx * dx;     //    /\x^2
                dy2 += dy * dy;     //    /\y^2
            }
            E[y][x] = sqrt(dx2 + dy2); 
        }
    }
}

// Finding one Seams using DP
static void FindSeam(float **E, int H, int W, int *seam, float **M, int **back) {
    const float INF = 1e30f;
    // Initialize first row
    for (int x = 0; x < W; ++x) { 
        M[0][x] = E[0][x];  
        back[0][x] = -1; 
    }

    for (int y = 1; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float upL = (x > 0) ? M[y-1][x-1] : INF; // cost of coming from top-left
            float up = M[y-1][x];                   // cost of coming from straight above
            float upR = (x < W - 1) ? M[y-1][x+1] : INF; // cost of coming from top-right
            float best = up;   // Assume best cost if coming from straight above
            int parent = x;
            if (upL < best) { best = upL; parent = x - 1; }
            if (upR < best) { best = upR; parent = x + 1; }
            M[y][x] = E[y][x] + best;         
            back[y][x] = parent;           
        }
    }

    // Find min at last row by scanning last row of M
    int bestX = 0; 
    float bestVal = M[H-1][0];   // Assume best is at (0,0)
    for (int x = 1; x < W; ++x) {
        float v = M[H-1][x];    
        if (v < bestVal) { bestVal = v; bestX = x; }
    }

    // Backtracking to find the seam path
    int currentX = bestX;
    for (int y = H - 1; y >= 0; --y) {
        seam[y] = currentX;
        int parent = back[y][currentX];  
        currentX = parent;
    }
}

// Remove one vertical seam by copying pixels to a new cv::Mat smaller by 1 column.
static void RemSeam(cv::Mat &img, const int *seam) {
    int H = img.rows;
    int W = img.cols;
    int C = img.channels();
    cv::Mat dst(H, W - 1, img.type());
    for (int y = 0; y < H; ++y) {
        const unsigned char *srow = img.ptr<unsigned char>(y);
        unsigned char *drow = dst.ptr<unsigned char>(y);
        int skip = seam[y];
        int dx = 0;
        for (int x = 0; x < W; ++x) {
            if (x == skip) continue;
            int si = x * C; //channel should be 3
            int di = dx * C; //channel should be 3
            // copy channel bytes one by one
            for (int c = 0; c < C; ++c) drow[di + c] = srow[si + c];
            ++dx;
        }
    }
    img = dst;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        cerr << "Usage: " << argv[0] << " <input_image> <target_height> <target_width>\n";
        return 1;
    }

    string inputPath(argv[1]);

    int targetH = atoi(argv[2]);
    int targetW = atoi(argv[3]);
    if (targetH <= 0 || targetW <= 0) {
        cerr << "Targets must be positive integers.\n";
        return 1;
    }

    cv::Mat img = cv::imread(inputPath, cv::IMREAD_COLOR);
    if (img.empty()) {
        cerr << "Can't read '" << inputPath << "'\n";
        return 1;
    }
    if (img.channels() != 3) {
        cerr << "Expect RGB color image\n";
        return 1;
    }

    int origH = img.rows;
    int origW = img.cols;
    if (targetW > origW || targetH > origH) {
        cerr << "Target must be <= original (" << origW << " x " << origH << ")\n";
        return 1;
    }

    fs::path inPath(inputPath);
    string ext = inPath.has_extension() ? inPath.extension().string() : ".png";
    fs::path outPath = inPath.parent_path() / ("output" + ext);

    cout << "Original: " << origW << " x " << origH << "\n";
    cout << "Removing " << (origW - targetW) << " vertical seams and " << (origH - targetH) << " horizontal seams...\n";

    int removeV = origW - targetW;
    int removeH = origH - targetH;
    int total = removeV + removeH;
    int done = 0;
    progress(done, total);

    int maxDim = (origH > origW) ? origH : origW;       
    float **E = new float*[maxDim];                     
    float **M = new float*[maxDim];                    
    int   **B = new int*[maxDim];                      
    for (int y = 0; y < maxDim; ++y) {                 
        E[y] = new float[maxDim];                      
        M[y] = new float[maxDim];                      
        B[y] = new int[maxDim];                        
    }

    int *seam = new int[(size_t)maxDim];                

    // Remove vertical seams
    for (int i = 0; i < removeV; ++i) {
        compute_energy(img, E);
        FindSeam(E, img.rows, img.cols, seam, M, B);
        RemSeam(img, seam);
        ++done;
        progress(done, total);
    }

    // Remove horizontal seams via transpose
    if (removeH > 0) {                          // An if-check to avoid unneeded transpose
        cv::Mat transposed;
        cv::transpose(img, transposed);
        img = transposed;

        for (int i = 0; i < removeH; ++i) {
            compute_energy(img, E);
            FindSeam(E, img.rows, img.cols, seam, M, B);
            RemSeam(img, seam);
            ++done;
            progress(done, total);
        }
        cv::transpose(img, transposed);
        img = transposed;
    }
    cout << "\n";

    bool ok = cv::imwrite(outPath, img);
    if (!ok) {
        cerr << "Failed to write '" << outPath << "'\n";
        // free memory
        for (int y = 0; y < maxDim; ++y) {             
            delete[] E[y]; delete[] M[y]; delete[] B[y];
        }
        delete[] E; delete[] M; delete[] B; delete[] seam;
        return 1;
    }

    cout << "Resized: " << img.cols << " x " << img.rows << "\n";
    cout << "Saved: " << outPath << "\n";

    // freeing buffers
    for (int y = 0; y < maxDim; ++y) {                 
        delete[] E[y]; delete[] M[y]; delete[] B[y];
    }
    delete[] E;
    delete[] M;
    delete[] B;
    delete[] seam;

    return 0;
}
