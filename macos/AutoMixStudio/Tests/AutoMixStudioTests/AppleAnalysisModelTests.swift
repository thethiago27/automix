import XCTest
@testable import AutoMixCore

/// Campos da camada Apple MusicUnderstanding no contrato da API (`/api/state`, `/api/tracks/{id}/waveform`).
final class AppleAnalysisModelTests: XCTestCase {
    private let decoder = JSONDecoder()

    func testTrackSummaryDecodesAppleFieldsAndDefaultsForLegacy() throws {
        let apple = """
        {"track_id": "t1", "name": "Faixa", "bpm": 128, "analysis_backend": "apple_music",
         "mean_pace": 21.6, "key_changes": 2}
        """
        let a = try decoder.decode(TrackSummary.self, from: Data(apple.utf8))
        XCTAssertTrue(a.isAppleAnalysis)
        XCTAssertEqual(a.meanPace ?? 0, 21.6, accuracy: 1e-9)
        XCTAssertEqual(a.keyChanges, 2)

        let fallbackGrid = try decoder.decode(
            TrackSummary.self,
            from: Data(#"{"track_id": "t2", "analysis_backend": "apple_music+librosa"}"#.utf8)
        )
        XCTAssertTrue(fallbackGrid.isAppleAnalysis)

        // JSON de antes da integração: sem os campos novos, nada quebra
        let legacy = try decoder.decode(TrackSummary.self, from: Data(#"{"track_id": "t3", "bpm": 124}"#.utf8))
        XCTAssertEqual(legacy.analysisBackend, "librosa")
        XCTAssertFalse(legacy.isAppleAnalysis)
        XCTAssertNil(legacy.meanPace)
        XCTAssertEqual(legacy.keyChanges, 0)
    }

    func testWaveformDecodesInstrumentLanesPaceAndKeySegments() throws {
        let json = """
        {
          "track_id": "t1", "duration": 8.0, "bpm": 120.0,
          "beats": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
          "downbeats": [0, 4],
          "analysis_backend": "apple_music",
          "instruments": {"vocal": [0, 0, 0.7, 0.7, 0.7, 0, 0, 0],
                          "drum": [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
                          "bass": [0, 0, 0, 0, 0.7, 0.7, 0.7, 0.7],
                          "other": [0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4]},
          "pace": [15, 15, 15, 15, 30, 30, 45, 45],
          "key_segments": [{"start_beat": 0, "end_beat": 4, "key": "8A", "key_name": "A minor"},
                           {"start_beat": 4, "end_beat": 8, "key": "9A", "key_name": "E minor"}],
          "phrase_boundaries": [0, 4],
          "loudness_short_term": [-12, -12, -11, -11, -10, -10, -9, -9]
        }
        """
        let wf = try decoder.decode(TrackWaveformData.self, from: Data(json.utf8))
        XCTAssertTrue(wf.isAppleAnalysis)
        XCTAssertFalse(wf.instruments.isEmpty)
        XCTAssertEqual(wf.instruments.bass.count, 8)
        XCTAssertEqual(wf.keySegments.map(\.key), ["8A", "9A"])
        XCTAssertEqual(wf.keySegments.last?.startBeat, 4)
        XCTAssertEqual(wf.phraseBoundaries, [0, 4])
        XCTAssertEqual(wf.loudnessShortTerm.count, 8)

        // 120 BPM em 4/4 = 30 compassos/min: 15 -> 0,5; 30 -> 1,0; 45 recorta em 1,0
        XCTAssertEqual(wf.beatsPerBar, 4)
        XCTAssertEqual(wf.paceIntensity, [0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0])
    }

    func testLegacyWaveformHasEmptyAppleLayers() throws {
        let wf = try decoder.decode(
            TrackWaveformData.self,
            from: Data(#"{"track_id": "t1", "duration": 4.0, "bpm": 124, "downbeats": [1, 5, 9, 13]}"#.utf8)
        )
        XCTAssertFalse(wf.isAppleAnalysis)
        XCTAssertTrue(wf.instruments.isEmpty)
        XCTAssertTrue(wf.pace.isEmpty)
        XCTAssertTrue(wf.paceIntensity.isEmpty)
        XCTAssertTrue(wf.keySegments.isEmpty)
        XCTAssertEqual(wf.beatsPerBar, 4)

        // Compasso ternário inferido pelos downbeats
        let waltz = try decoder.decode(
            TrackWaveformData.self,
            from: Data(#"{"track_id": "t2", "bpm": 90, "downbeats": [0, 3, 6, 9], "pace": [30]}"#.utf8)
        )
        XCTAssertEqual(waltz.beatsPerBar, 3)
        XCTAssertEqual(waltz.paceIntensity, [1.0])
    }
}
