import Foundation
import XCTest
@testable import AutoMixCore

private final class MockURLProtocol: URLProtocol, @unchecked Sendable {
    private static let lock = NSLock()
    private static var handler: (@Sendable (URLRequest, Data?) throws -> (HTTPURLResponse, Data))?

    static func setHandler(_ block: (@Sendable (URLRequest, Data?) throws -> (HTTPURLResponse, Data))?) {
        lock.lock()
        handler = block
        lock.unlock()
    }

    override class func canInit(with request: URLRequest) -> Bool {
        true
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest {
        request
    }

    override func startLoading() {
        Self.lock.lock()
        let currentHandler = Self.handler
        Self.lock.unlock()

        guard let currentHandler else {
            client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
            return
        }

        let bodyData = Self.extractBody(from: request)
        do {
            let (response, data) = try currentHandler(request, bodyData)
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}

    private static func extractBody(from request: URLRequest) -> Data? {
        if let body = request.httpBody {
            return body
        }
        guard let stream = request.httpBodyStream else { return nil }
        stream.open()
        defer { stream.close() }
        var data = Data()
        let bufferSize = 4096
        let buffer = UnsafeMutablePointer<UInt8>.allocate(capacity: bufferSize)
        defer { buffer.deallocate() }
        while stream.hasBytesAvailable {
            let readCount = stream.read(buffer, maxLength: bufferSize)
            if readCount > 0 {
                data.append(buffer, count: readCount)
            } else {
                break
            }
        }
        return data
    }
}

@MainActor
final class APIClientTests: XCTestCase {
    private func makeClient(baseURL: String = "http://127.0.0.1:9123") -> StudioAPIClient {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MockURLProtocol.self]
        let session = URLSession(configuration: config)
        return StudioAPIClient(baseURL: URL(string: baseURL)!, session: session)
    }

    override func tearDown() {
        MockURLProtocol.setHandler(nil)
        super.tearDown()
    }

    func testURLResolutionHelpers() {
        let client = makeClient(baseURL: "http://127.0.0.1:8456")

        XCTAssertEqual(client.resolveURL("/api/health")?.absoluteString, "http://127.0.0.1:8456/api/health")
        XCTAssertEqual(client.resolveURL("https://example.com/audio.wav")?.absoluteString, "https://example.com/audio.wav")
        XCTAssertEqual(client.resolveURL("file:///tmp/test.wav")?.absoluteString, "file:///tmp/test.wav")
        XCTAssertNil(client.resolveURL("   "))

        XCTAssertEqual(
            client.trackAudioURL(trackId: "trk/1#a?b").absoluteString,
            "http://127.0.0.1:8456/api/audio/track/trk%2F1%23a%3Fb"
        )

        XCTAssertEqual(
            client.artifactAudioURL(relPath: "/renders/set.wav", projectId: "proj-1").absoluteString,
            "http://127.0.0.1:8456/api/audio/artifact/renders/set.wav?p=proj-1"
        )
        XCTAssertEqual(
            client.artifactAudioURL(relPath: "renders/set.wav", projectId: nil).absoluteString,
            "http://127.0.0.1:8456/api/audio/artifact/renders/set.wav"
        )

        let pathURL = client.pathAudioURL(path: "/Users/dj/set/mix final.wav")
        let comps = URLComponents(url: pathURL, resolvingAgainstBaseURL: false)
        XCTAssertEqual(comps?.path, "/api/audio/path")
        XCTAssertEqual(comps?.queryItems?.first(where: { $0.name == "path" })?.value, "/Users/dj/set/mix final.wav")
    }

    func testETagTrackingAndIfMatchHeaderAndNullPlanClearsETag() async throws {
        let client = makeClient()
        let minimalPlanJSON: (String) -> String = { etag in
            """
            {
              "plan": {
                "version": 3,
                "etag": "\(etag)",
                "master": {"sample_rate": 44100, "target_lufs": -14, "true_peak_db": -1, "energy_arc": "club_peak", "crossover_low_hz": 250, "crossover_high_hz": 2500},
                "tracks": [],
                "transitions": [],
                "notes": [],
                "estimated_duration_sec": 0,
                "yaml": ""
              }
            }
            """
        }

        // Step 1: getPlan remembers plan.etag
        MockURLProtocol.setHandler { req, _ in
            XCTAssertEqual(req.url?.path, "/api/plan")
            XCTAssertNil(req.value(forHTTPHeaderField: "If-Match"))
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (resp, Data(minimalPlanJSON("etag-v3").utf8))
        }

        _ = try await client.getPlan()
        XCTAssertEqual(client.planEtag, "etag-v3")

        // Step 2: updateYaml sends If-Match: etag-v3 and receives updated etag
        MockURLProtocol.setHandler { req, body in
            XCTAssertEqual(req.url?.path, "/api/plan/yaml")
            XCTAssertEqual(req.httpMethod, "PUT")
            XCTAssertEqual(req.value(forHTTPHeaderField: "If-Match"), "etag-v3")
            let obj = try JSONSerialization.jsonObject(with: body ?? Data()) as? [String: Any]
            XCTAssertEqual(obj?["yaml_text"] as? String, "notes: [ok]")
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (resp, Data(minimalPlanJSON("etag-v4").utf8))
        }

        _ = try await client.updateYaml("notes: [ok]")
        XCTAssertEqual(client.planEtag, "etag-v4")

        // Step 3: state() with plan: null clears planEtag
        let nullPlanSnapshot = """
        {
          "version": "0.9.4",
          "studio_root": "/tmp",
          "workspace": "/tmp/p",
          "project": {"id": "p1", "name": "P1", "description": "", "path": "/tmp/p", "is_managed": true, "exists": true, "is_active": true, "track_count": 0, "has_plan": false, "transition_count": 0, "has_render": false, "created_at": 0, "updated_at": 0, "last_opened_at": 0},
          "projects": [],
          "ui_state": {},
          "missing_files": [],
          "tracks": [],
          "plan": null,
          "models": [],
          "jobs": [],
          "train_history": [],
          "training_data": {"reviewed_transitions": 0, "style_changed": 0}
        }
        """
        MockURLProtocol.setHandler { req, _ in
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (resp, Data(nullPlanSnapshot.utf8))
        }
        _ = try await client.state()
        XCTAssertNil(client.planEtag)
    }

    func testAPIError409And412ConflictDetectionAndParsing() async {
        XCTAssertTrue(isPlanConflict(APIError(message: "conflict", status: 409)))
        XCTAssertTrue(isPlanConflict(APIError(message: "precondition", status: 412)))
        XCTAssertFalse(isPlanConflict(APIError(message: "bad request", status: 400)))
        XCTAssertFalse(isPlanConflict(APIError(message: "server error", status: 500)))
        XCTAssertFalse(isPlanConflict(URLError(.timedOut)))

        let client = makeClient()

        // 412 with string detail
        MockURLProtocol.setHandler { req, _ in
            let payload = #"{"detail":"O mix mudou desde que a tela foi carregada."}"#
            let resp = HTTPURLResponse(url: req.url!, statusCode: 412, httpVersion: nil, headerFields: nil)!
            return (resp, Data(payload.utf8))
        }

        do {
            _ = try await client.undoPlan()
            XCTFail("Expected 412 APIError")
        } catch let err as APIError {
            XCTAssertEqual(err.status, 412)
            XCTAssertTrue(isPlanConflict(err))
            XCTAssertEqual(err.message, "O mix mudou desde que a tela foi carregada.")
        } catch {
            XCTFail("Unexpected error type: \(error)")
        }

        // 409 with structured object detail
        MockURLProtocol.setHandler { req, _ in
            let payload = #"{"detail":{"message":"Conflito com alterações manuais","user_changes":["Faixa 1 alterada"]}}"#
            let resp = HTTPURLResponse(url: req.url!, statusCode: 409, httpVersion: nil, headerFields: nil)!
            return (resp, Data(payload.utf8))
        }

        do {
            _ = try await client.applyPendingReview(overwrite: false)
            XCTFail("Expected 409 APIError")
        } catch let err as APIError {
            XCTAssertEqual(err.status, 409)
            XCTAssertTrue(isPlanConflict(err))
            XCTAssertEqual(err.message, "Conflito com alterações manuais")
            XCTAssertEqual(err.data?["user_changes"]?.arrayValue?.first?.stringValue, "Faixa 1 alterada")
        } catch {
            XCTFail("Unexpected error type: \(error)")
        }
    }

    func testUpdatePlanTrackAndUpdateTransitionPayloadEncoding() async throws {
        let client = makeClient()
        let planResponseJSON = """
        {
          "plan": {
            "version": 8,
            "etag": "etag-v8",
            "master": {"sample_rate": 44100, "target_lufs": -14, "true_peak_db": -1, "energy_arc": "warmup_peak_cooldown", "crossover_low_hz": 250, "crossover_high_hz": 2500},
            "tracks": [],
            "transitions": [],
            "notes": [],
            "estimated_duration_sec": 0,
            "yaml": ""
          }
        }
        """

        // Test updatePlanTrack
        MockURLProtocol.setHandler { req, body in
            XCTAssertEqual(req.url?.path, "/api/plan/tracks/2")
            XCTAssertEqual(req.httpMethod, "PUT")
            XCTAssertEqual(req.value(forHTTPHeaderField: "Content-Type"), "application/json")
            let obj = try JSONSerialization.jsonObject(with: body ?? Data()) as? [String: Any]
            XCTAssertEqual(obj?["cue_in"] as? Int, 32)
            XCTAssertEqual(obj?["cue_out"] as? Int, 480)
            XCTAssertEqual(obj?["pitch_shift_semitones"] as? Int, 1)
            XCTAssertEqual(obj?["gain_db"] as? Double, -1.5)
            let fx = obj?["fx"] as? [[String: Any]]
            XCTAssertEqual(fx?.first?["kind"] as? String, "filter_sweep")
            XCTAssertEqual(fx?.first?["at_beat"] as? Double, 128.0)
            let loops = obj?["loops"] as? [[String: Any]]
            XCTAssertEqual(loops?.first?["mode"] as? String, "ramp_hpf")
            XCTAssertEqual(loops?.first?["role"] as? String, "solo_hook")
            let cuts = obj?["cuts"] as? [[String: Any]]
            XCTAssertEqual(cuts?.first?["start_beat"] as? Int, 256)
            XCTAssertEqual(cuts?.first?["end_beat"] as? Int, 288)

            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (resp, Data(planResponseJSON.utf8))
        }

        let trackPatch = UpdatePlanTrackPatch(
            cueIn: 32,
            cueOut: 480,
            pitchShiftSemitones: 1,
            gainDb: -1.5,
            fx: [EffectSpec(kind: .filter_sweep, atBeat: 128, durationBeats: 8, params: ["mode": "hp"])],
            loops: [LoopSpec(atBeat: 64, lengthBeats: 4, repeats: 2, mode: .ramp_hpf, role: .solo_hook)],
            cuts: [BeatCut(startBeat: 256, endBeat: 288, reason: "curto")]
        )
        let trackRes = try await client.updatePlanTrack(2, patch: trackPatch)
        XCTAssertEqual(trackRes.plan.etag, "etag-v8")

        // Test updateTransition
        MockURLProtocol.setHandler { req, body in
            XCTAssertEqual(req.url?.path, "/api/plan/transitions/1")
            XCTAssertEqual(req.httpMethod, "PUT")
            XCTAssertEqual(req.value(forHTTPHeaderField: "If-Match"), "etag-v8")
            let obj = try JSONSerialization.jsonObject(with: body ?? Data()) as? [String: Any]
            XCTAssertEqual(obj?["style"] as? String, "echo_out")
            XCTAssertEqual(obj?["beats"] as? Int, 32)
            XCTAssertEqual(obj?["tempo_ramp"] as? String, "s_curve")
            XCTAssertEqual(obj?["use_stems"] as? Bool, true)
            XCTAssertEqual(obj?["stem_mode"] as? String, "vocal_bridge_a")
            XCTAssertEqual(obj?["clear_fx_in"] as? Bool, true)
            XCTAssertEqual(obj?["clear_loop_b"] as? Bool, true)
            XCTAssertEqual(obj?["template"] as? String, "bass_swap")
            let fxOut = obj?["fx_out"] as? [String: Any]
            XCTAssertEqual(fxOut?["kind"] as? String, "echo_out")
            let loopA = obj?["loop_a"] as? [String: Any]
            XCTAssertEqual(loopA?["role"] as? String, "loop_out")
            let curves = obj?["curves"] as? [String: Any]
            XCTAssertEqual(curves?["eq_a_low"] as? [Double], [0.0, -1.0])

            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (resp, Data(planResponseJSON.utf8))
        }

        let trPatch = UpdateTransitionPatch(
            style: .echo_out,
            beats: 32,
            tempoRamp: .s_curve,
            useStems: true,
            stemMode: .vocal_bridge_a,
            fxOut: EffectSpec(kind: .echo_out, atBeat: 0, durationBeats: 8),
            loopA: LoopSpec(atBeat: 400, lengthBeats: 4, repeats: 2, mode: .echo_fade, role: .loop_out),
            clearFxIn: true,
            clearLoopB: true,
            curves: AutomationCurves(u: [0.0, 1.0], gainA: [1.0, 0.0], gainB: [0.0, 1.0], eqALow: [0.0, -1.0]),
            template: .bass_swap
        )
        let trRes = try await client.updateTransition(1, patch: trPatch)
        XCTAssertEqual(trRes.plan.version, 8)
    }

    func testAutoPlanPayloadSendsThePlannerChoice() throws {
        let engine = try JSONSerialization.jsonObject(
            with: JSONEncoder().encode(AutoPlanRequestPayload())
        ) as? [String: Any]
        XCTAssertEqual(engine?["planner"] as? String, "engine")
        XCTAssertEqual(engine?["auto_review"] as? Bool, false)

        let llm = AutoPlanRequestPayload(
            autoReview: false,
            reviewModel: "gemini-4-neon",
            reviewInstructions: "começar calmo",
            reviewAudioListen: true,
            planner: .llm
        )
        let obj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(llm)) as? [String: Any]
        XCTAssertEqual(obj?["planner"] as? String, "llm")
        XCTAssertEqual(obj?["review_model"] as? String, "gemini-4-neon")
        XCTAssertEqual(obj?["review_instructions"] as? String, "começar calmo")
        XCTAssertEqual(obj?["review_audio_listen"] as? Bool, true)
        XCTAssertEqual(MixPlannerKind(rawValue: "llm"), .llm)

        let revPayload = ReviewPlanRequestPayload(
            modelId: "gemini-4-neon",
            includeDiagnosticImage: true,
            includeTransitionAudio: true
        )
        let revObj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(revPayload)) as? [String: Any]
        XCTAssertEqual(revObj?["include_diagnostic_image"] as? Bool, true)
        XCTAssertEqual(revObj?["include_transition_audio"] as? Bool, true)
    }
}
