import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.ArrayList;
import java.util.List;

public class BatchInferenceClient {

    private static final String API_URL = "http://localhost:8000/predict";
    private static final int NUM_REQUESTS = 1000;
    private static final int THREAD_POOL_SIZE = 20;

    private static final AtomicInteger successCount = new AtomicInteger(0);
    private static final AtomicInteger errorCount = new AtomicInteger(0);

    // Some mock toxic and non-toxic comments
    private static final String[] MOCK_COMMENTS = {
        "This is a totally normal comment about the weather.",
        "You are an absolute idiot and I hate you!",
        "Can someone explain how to use the new API?",
        "I will find you and destroy your life.",
        "Thank you so much for the helpful tutorial!",
        "Shut up, nobody cares about your stupid opinion."
    };

    public static void main(String[] args) {
        System.out.println("Starting Java Enterprise Batch Inference Client...");
        System.out.println("Target API: " + API_URL);
        System.out.println("Total Requests to send: " + NUM_REQUESTS);
        System.out.println("Thread Pool Size: " + THREAD_POOL_SIZE);

        HttpClient client = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_2)
                .connectTimeout(Duration.ofSeconds(10))
                .build();

        ExecutorService executor = Executors.newFixedThreadPool(THREAD_POOL_SIZE);
        
        long startTime = System.currentTimeMillis();

        for (int i = 0; i < NUM_REQUESTS; i++) {
            final int index = i;
            executor.submit(() -> {
                String comment = MOCK_COMMENTS[index % MOCK_COMMENTS.length];
                
                // Escape quotes for basic JSON (using basic replace for simplicity in standard Java)
                String safeComment = comment.replace("\"", "\\\"");
                String jsonPayload = String.format("{\"text\": \"%s\", \"return_probs\": true}", safeComment);

                HttpRequest request = HttpRequest.newBuilder()
                        .uri(URI.create(API_URL))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(jsonPayload))
                        .build();

                try {
                    HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());
                    if (response.statusCode() == 200) {
                        successCount.incrementAndGet();
                    } else {
                        errorCount.incrementAndGet();
                        System.err.println("API Error: " + response.statusCode() + " - " + response.body());
                    }
                } catch (Exception e) {
                    errorCount.incrementAndGet();
                    // System.err.println("Request failed: " + e.getMessage());
                }
            });
        }

        // Shutdown and wait
        executor.shutdown();
        try {
            executor.awaitTermination(5, TimeUnit.MINUTES);
        } catch (InterruptedException e) {
            System.err.println("Batch processing interrupted!");
        }

        long endTime = System.currentTimeMillis();
        long durationMs = endTime - startTime;
        double durationSec = durationMs / 1000.0;
        double reqPerSec = NUM_REQUESTS / durationSec;

        System.out.println("\n=== Batch Processing Complete ===");
        System.out.println("Total Requests: " + NUM_REQUESTS);
        System.out.println("Successful: " + successCount.get());
        System.out.println("Failed: " + errorCount.get());
        System.out.println("Total Time: " + durationSec + " seconds");
        System.out.printf("Throughput: %.2f requests/second\n", reqPerSec);
    }
}
