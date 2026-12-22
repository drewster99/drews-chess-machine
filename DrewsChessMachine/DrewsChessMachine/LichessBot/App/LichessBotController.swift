import AppKit
import Foundation

/// Everything the bot's runtime reports, funneled onto the main actor in
/// order. Game sessions, the manager, the gate, the reconciler and the API
/// client all run off the main actor; they `yield` here without waiting, so
/// a busy main thread can never delay a move (plan §15: no global hub for
/// game traffic).
enum LichessBotControllerEvent: Sendable {
    case game(String, LichessBotGameEvent)
    case request(LichessBotRequestRecord)
    case manager(LichessBotManagerEvent)
    case gate(LichessBotGateEvent)
    case reconciler(LichessBotReconcilerEvent)
    case journalWriteFailed(gameID: String, error: String)
    case gameFinished(gameID: String)
}

/// The game observer the sessions report to: it forwards to the controller's
/// event stream without blocking.
struct LichessBotControllerFeed: LichessBotGameObserver {
    let continuation: AsyncStream<LichessBotControllerEvent>.Continuation

    func gameEvent(gameID: String, _ event: LichessBotGameEvent) async {
        continuation.yield(.game(gameID, event))
    }
}

/// Where the controller gets its connection to Lichess and the stored
/// token, and how it answers a quit it deferred. The app uses `live`; tests
/// substitute a scripted transport, a fixed token and a recorded quit reply
/// so a whole runtime — and a quit — runs without the network, the Keychain
/// or terminating the test host.
struct LichessBotControllerServices: Sendable {
    /// Brings up the Lichess Bot window when the controller needs the
    /// operator to see it: going offline or quitting with games in play
    /// (the "Finishing games" state lives in that window). The app opens
    /// the real window; a test passes its own, so no test puts a
    /// live-looking bot window on screen (one did on 2026-10-10 and was
    /// mistaken for the running bot). Required, so a new test can't forget
    /// it. The menu command and the status chip open the window directly:
    /// those are the operator's own clicks.
    let openBotWindow: @MainActor @Sendable (_ controller: LichessBotController) -> Void
    let makeTransport: @Sendable () -> any LichessBotTransport
    /// The stored token for a Lichess account id, or nil if none is stored.
    /// Called on the file queue (Keychain calls block).
    let readToken: @Sendable (_ accountID: String) throws -> String?
    /// Answers an `applicationShouldTerminate` the controller deferred with
    /// `.terminateLater`: true lets the app quit, false cancels the quit.
    /// The app answers AppKit; only a test that quits needs its own.
    var replyToTerminate: @MainActor @Sendable (_ shouldTerminate: Bool) -> Void = { shouldTerminate in
        NSApp.reply(toApplicationShouldTerminate: shouldTerminate)
        if !shouldTerminate {
            // A cancelled quit can be asked for again by the next SIGTERM
            // or ⌘Q.
            EarlyStopCoordinator.shared.quitWasCancelled()
        }
    }
    /// Reads model files for the bot's generations. The app reads the file
    /// itself; a test counts or scripts the reads.
    var modelFileLoader: LichessBotModelFileLoader = .live
    /// Lists the models folder for the follow-lineage source. The app scans
    /// `Models/`; a test scans a folder of its own, never the real one.
    var makeModelFolderScanner: @Sendable () -> any LichessBotModelFolderScanning = {
        LichessBotModelsFolderScanner(directory: CheckpointPaths.modelsDir)
    }
    /// Awaited as going online begins each step. The app does nothing here;
    /// a test holds a step to press Go Offline, apply settings or quit
    /// inside it. Every step is followed by a stop check, so whatever
    /// happens while this waits is honoured before any stream opens.
    var goingOnlineStepBegan: @MainActor @Sendable (_ step: LichessBotGoingOnlineStep) async -> Void = { _ in }
    /// Called as going online begins: starts reading the model headers the
    /// model pickers and the follow-lineage source need, in the background
    /// (`LichessBotModelHeaderPrefetch`), so a picker opened later is ready.
    /// The app's `live` prefetches `Models/` and `Sessions/`; a test's
    /// services read nothing unless the test sets it, so no test reads (or
    /// writes the header cache of) the real folders.
    var prefetchModelHeaders: @Sendable () -> Void = {}

    static let live = LichessBotControllerServices(
        openBotWindow: { controller in LichessBotWindowLauncher.openWindow(controller: controller) },
        makeTransport: {
            LichessBotURLSessionTransport(
                makeConfiguration: { .ephemeral },
                onRequestConnectionsReset: { reset in
                    SessionLogger.shared.log("[LICHESS-BOT] request connections reset after \(reset.failures) consecutive requests got no answer (last: \(LichessBotRedaction.redact(reset.lastFailure))); requests now use new connections (generation \(reset.generation))")
                }
            )
        },
        readToken: { accountID in try LichessBotTokenStore().read(account: accountID) },
        // The follow-lineage source's checks go through the app's shared
        // header store, so they join the prefetch and the pickers' scans.
        makeModelFolderScanner: { LichessBotSharedModelHeaderScanner(store: .shared) },
        prefetchModelHeaders: { LichessBotModelHeaderPrefetch.start(store: .shared) }
    )
}

/// Owns the Lichess bot's lifecycle and publishes its state to the UI (plan
/// §13, §14, §15). One per app, created at app level and kept for the app's
/// lifetime: closing the window never stops the bot.
///
/// **States.** Offline → Connecting → Online. From Online: Draining (no new
/// games; running games finish, then Offline), or Error (token, takeover,
/// breaker, an unexpected stop), which stays until the operator acts.
///
/// **Runtime.** Going online builds a fresh runtime — instance lock,
/// request gate, API client, model slots, journal writer, record store,
/// reconciler and session manager — and going offline tears it down. The
/// token is read from the Keychain once, when going online.
@MainActor
@Observable
final class LichessBotController {

    enum ConnectionState: Equatable {
        case offline
        case connecting
        case online
        case draining
        case error(String)

        var label: String {
            switch self {
            case .offline: return "Offline"
            case .connecting: return "Connecting"
            case .online: return "Online"
            case .draining: return "Draining"
            case .error: return "Error"
            }
        }
    }

    enum TokenState: Equatable {
        case unknown
        case none
        case checking
        case saved(LichessBotTokenInfo)
        case error(String)
    }

    /// Why the "Finishing games" sheet is up (plan §13).
    enum FinishingPurpose: Equatable {
        case goOffline
        case quit
    }

    /// Who sent an outgoing challenge. A decline is answered differently
    /// for each: only a challenge matchmaking picked may be resent as casual
    /// automatically (`LichessBotMatchmakingSettings.fallBackToCasual`); the
    /// operator's own challenges only ever get the manual offer, and the
    /// automatic resend itself is never resent, so a decline can't start a
    /// loop.
    enum ChallengeOrigin: Equatable {
        /// The operator, from the Challenge sheet.
        case manual
        /// The operator's Resend as Casual after a rated challenge was
        /// declined.
        case casualResendOffer
        /// The operator's challenge queue.
        case challengeQueue
        /// A matchmaking pass, started by `trigger`, filling slots the way
        /// `fillMode` does, picked `opponent` from the online-bots list.
        /// `fillMode` and `opponent` are kept so a casual resend is checked
        /// against the same slot rule and candidate rules as the pass that
        /// picked them; `trigger` is recorded in the challenge log (OD-13).
        case matchmaking(trigger: LichessBotMatchmakingTrigger, fillMode: LichessBotMatchmakingSettings.FillMode, opponent: LichessBotUserSummary)
        /// Matchmaking's one automatic casual resend of a declined rated
        /// challenge.
        case matchmakingCasualResend

        /// Who sent it, as the challenge log records it: the one mapping to
        /// the persisted form.
        var sender: LichessBotChallengeSender {
            switch self {
            case .manual: return .challengeSheet
            case .casualResendOffer: return .casualResendOffer
            case .challengeQueue: return .challengeQueue
            case .matchmaking(let trigger, let fillMode, _): return .matchmaking(trigger: trigger, fillMode: fillMode)
            case .matchmakingCasualResend: return .matchmakingCasualResend
            }
        }
    }

    /// Where rebuilding the challenge history from the protocol log stands.
    enum ChallengeHistoryStatus: Equatable {
        case notBuilt
        /// No Lichess account is configured, so no direction can be told.
        case noAccount
        case rebuilding
        case ready(LichessBotChallengeReconstructionStore.Outcome, at: Date)
        case failed(String)
    }

    struct PendingChallenge: Equatable {
        let id: String
        let username: String
        let sentAt: Date
        /// What was asked for, so a decline can offer the same challenge
        /// adjusted.
        let request: LichessBotOutgoingChallenge
        let origin: ChallengeOrigin
        /// Bot or human, from the online check before the send: only a
        /// challenge to a bot can add to Lichess' bot-game count.
        let opponentKind: LichessBotChallengeOpponentKind
    }

    /// A rated challenge the player declined with Lichess's `casual` reason
    /// ("please send me a casual challenge instead"): the same challenge,
    /// unrated, ready to send.
    struct CasualResendOffer: Equatable {
        let username: String
        let request: LichessBotOutgoingChallenge
    }

    /// An opponent's public profile, fetched once per app session (plan
    /// §14.3b).
    enum OpponentProfile: Equatable {
        case loading
        /// `crosstableError` is set when only the head-to-head failed.
        case loaded(LichessBotUserSummary, crosstable: LichessBotCrosstable?, crosstableError: String?)
        case failed(String)
    }

    /// One alarm text. Raising the same text again updates `lastAt` and
    /// `repeatCount` instead of adding a row, so a condition that keeps
    /// failing can't bury the others.
    struct Alarm: Identifiable, Equatable {
        let id: Int
        let firstAt: Date
        var lastAt: Date
        let text: String
        var repeatCount: Int
    }

    // MARK: - Published state

    private(set) var connection: ConnectionState = .offline
    private(set) var settings: LichessBotSettings
    private(set) var settingsError: String?
    private(set) var tokenState: TokenState = .unknown
    private(set) var account: LichessBotAccount?
    private(set) var gateSnapshot: LichessBotRequestGate.Snapshot?
    private(set) var generation: LichessBotGenerationInfo?
    /// The generation new games start with and how it got there (issue #20):
    /// mirrored from `LichessBotModelSlots.lastSwitch` at the moments
    /// `generation` is mirrored from the slots, and cleared with it. Unlike
    /// `generation`, a game start never overwrites it, so it always names the
    /// slots' current generation rather than the last game's.
    private(set) var modelInUse: LichessBotModelSwitch?
    /// What going online is doing; nil unless Connecting.
    private(set) var goingOnlineStep: LichessBotGoingOnlineStep?
    /// The operator pressed Go Offline while going online. Going online
    /// stops at its next step (the step in flight can't be interrupted), and
    /// until then the bot shows "Cancelling…". Cleared on every start and
    /// every end of going online, so it never reaches the next attempt.
    private(set) var goingOnlineCancelRequested = false
    /// Counts going-online attempts, so a progress update that arrives
    /// after its attempt ended is dropped.
    private var goingOnlineAttempt = 0
    /// The last model refresh or source switch that failed while online;
    /// nil once one succeeds.
    private(set) var modelRefreshFailure: LichessBotModelRefreshFailure?
    /// What the follow-lineage source found at its last check, while
    /// online; nil until a lineage was checked.
    private(set) var lineageFollowStatus: LichessBotLineageFollowStatus?
    /// Games in progress plus finished games kept for a while, oldest first.
    private(set) var games: [LichessBotLiveGame] = []
    private(set) var activeGameIDs: Set<String> = []
    /// Outgoing challenges still unanswered, oldest first (plan §7.1: games
    /// from them run in parallel, within the concurrent-game limit).
    private(set) var pendingChallenges: [PendingChallenge] = []
    /// Challenge POSTs under way, counted against the concurrent-game limit.
    /// (The per-opponent limit counts them in the manager, as reservations.)
    private var challengeSendsInFlight = 0
    /// Withdrawals of our unanswered challenges under way, by challenge id.
    /// Each removes its own entry when its request ends; shutdown waits for
    /// the rest.
    @ObservationIgnored private var challengeWithdrawals: [String: (token: UUID, task: Task<Void, Never>)] = [:]
    /// Games started today per opponent id, mirrored from the manager by the
    /// poll loop (the Challenge sheet warns past the daily per-opponent limit).
    private(set) var gamesTodayByOpponent: [String: Int] = [:]
    private(set) var lastChallengeOutcome: String?
    /// Set when the latest outgoing challenge was declined as "send me a
    /// casual challenge instead"; cleared by the next challenge sent.
    private(set) var casualResendOffer: CasualResendOffer?
    private(set) var oneGameRequested = false
    private(set) var alarms: [Alarm] = []
    /// Alarms dropped from the front of the list to keep it bounded; the
    /// session log keeps every one.
    private(set) var droppedAlarmCount = 0
    private static let alarmLimit = 200
    private(set) var unreconciledGameIDs: [String] = []
    private(set) var finishing: FinishingPurpose?
    private(set) var index: LichessBotIndex.File? {
        didSet {
            recordsByOpponent = LichessBotRecordSummary.byOpponent(rows: index?.rows ?? [])
            // The index holds one row per game (it is rebuilt when it
            // doesn't cover the records exactly), so no key repeats; the
            // closure only spares a trap if one ever did.
            ratingChangesByFiledGameID = Dictionary(
                (index?.rows ?? []).map { ($0.gameID, LichessBotGameRatingChange($0)) },
                uniquingKeysWith: { first, _ in first }
            )
            pastOpponents = LichessBotRecordSummary.pastOpponents(rows: index?.rows ?? [])
            indexedGameIDs = Set(index?.rows.map(\.gameID) ?? [])
            // The statistics take the new rows and their origins together
            // and compute once; `originsByGameID`'s own report is then a
            // no-op, its categories already taken.
            let origins = resolvedGameOrigins()
            if let index {
                recordStatistics.indexChanged(rows: index.rows, origins: origins.mapValues(\.category))
            }
            publishGameOrigins(origins)
            // Reported whenever the set of undecodable records changes (and so
            // at least once per launch): they are left out of every count.
            if let index, !index.unreadableRecords.isEmpty, index.unreadableRecords != oldValue?.unreadableRecords {
                raiseAlarm("\(index.unreadableRecords.count) game record(s) don't decode and are left out of the index: \(index.unreadableRecords.map(\.path).joined(separator: ", "))")
            }
        }
    }
    /// Everyone DCM has played, most recent first (the Challenge sheet's
    /// History tab), rebuilt with the games index.
    private(set) var pastOpponents: [LichessBotPastOpponent] = []
    /// DCM's results and rating change against each opponent (lowercased
    /// id), rebuilt when the games index loads, so tables can show them
    /// without scanning records.
    private(set) var recordsByOpponent: [String: LichessBotHeadToHead] = [:]
    /// Each filed game's rating change, by game id, rebuilt with the games
    /// index: what the live tiles and the game view show once a finished
    /// game is filed (its record carries Lichess's change). A game not in
    /// it is not filed yet.
    private(set) var ratingChangesByFiledGameID: [String: LichessBotGameRatingChange] = [:]
    private(set) var onlineBots: [LichessBotUserSummary] = []
    /// When `onlineBots` was last fetched successfully.
    private(set) var onlineBotsFetchedAt: Date?
    /// Favorites and bot limit times (plan §7.2); nil until loaded.
    private(set) var playerNotes: LichessBotPlayerNotes?
    /// Every outgoing challenge attempt of the rolling day and how it
    /// ended: the challenge-credit and outcome counts on the Overview. A
    /// fold of the challenge log (`LichessBotChallengeOutcomeLog.fold`,
    /// challenge-log plan P6), refolded whenever the challenge log or the
    /// rebuilt history changes; nil until the challenge log loads.
    /// `challenge-outcomes.json` is no longer read or written.
    private(set) var challengeOutcomeLog: LichessBotChallengeOutcomeLog?
    /// Every challenge another player sent DCM in the rolling day and how
    /// it ended: the incoming counts on the Overview. Folded from the same
    /// challenge log and rebuilt history, at the same moments, as
    /// `challengeOutcomeLog`; nil until the challenge log loads.
    private(set) var incomingChallengeOutcomeLog: LichessBotIncomingChallengeOutcomeLog?
    /// Online and playing flags by lowercased user id, from
    /// `/api/users/status`: the single store every Challenge-sheet tab reads.
    /// An id Lichess didn't answer for (unknown or closed) has no entry.
    private(set) var playerStatuses: [String: LichessBotUserStatus] = [:]
    /// When each id's status was last asked for, answered or not.
    private var playerStatusFetchedAt: [String: Date] = [:]
    /// How old a status may get before a visible list asks again.
    static let playerStatusMaximumAge: TimeInterval = 120
    /// Opponent profiles by lowercased user id (plan §14.3b). Not
    /// persisted: each app session fetches fresh.
    private(set) var opponentProfiles: [String: OpponentProfile] = [:]
    /// A drain has finished its games and is filing their records before
    /// going offline.
    private(set) var isFilingRecords = false
    /// Outgoing challenges an automatic withdrawal was attempted for. One
    /// attempt per challenge: a failure raises an alarm once and leaves the
    /// Cancel button to the operator, rather than retrying (and alarming)
    /// on every poll.
    private var autoWithdrawAttemptedChallengeIDs: Set<String> = []
    /// The operator's challenges still to send (plan §7.3 A): the single
    /// source the Overview lists and the queue pump sends from. In memory
    /// only; going offline or quitting clears it.
    private(set) var challengeQueue = LichessBotChallengeQueue()
    /// A queue pump is running; at most one does, so entries go out one at
    /// a time.
    private var challengeQueuePumpRunning = false
    /// Matchmaking's send rate (plan §7.3 B). Kept across runtimes: Lichess
    /// counts challenges per account, not per connection.
    private(set) var matchmakingRateLimiter = LichessBotMatchmakingRateLimiter()
    /// A matchmaking pass, or matchmaking's automatic casual resend, is
    /// deciding or sending.
    private var matchmakingPassRunning = false
    /// Lowercased ids of bots whose automatic casual resend is waiting for a
    /// running matchmaking pass to finish. Counted as engaged by the
    /// candidate rules, so that pass can't pick the bot meanwhile (it has no
    /// decline cool-down yet, and no challenge pending).
    private var casualResendWaitingOpponentIDs: Set<String> = []
    /// Fill Open Slots' progress, for the Overview (one fill at a time).
    private(set) var fillOpenSlotsRun: LichessBotFillOpenSlotsRun = .idle
    /// The running fill, so Cancel can stop it (its sleeps end at once).
    private var fillOpenSlotsTask: Task<Void, Never>?
    /// The Overview's Fill Open Slots is filling slots.
    var isFillingOpenSlots: Bool { fillOpenSlotsRun.isRunning }
    /// What the latest matchmaking pass did, for the Overview.
    private(set) var matchmakingStatus: String?
    /// When the next automatic pass may run: after a send, the spacing;
    /// after a pass that found nobody, a longer wait.
    private var nextAutomaticMatchmakingPassAt = Date.distantPast
    /// Counts saves that changed what matchmaking decides by (its own
    /// settings or the challenge settings' slots and reserves). A pass's
    /// schedule was worked out under the settings it ran with: after the
    /// hourly cap that can be most of an hour away, so a raised cap would
    /// otherwise wait it out with the old pass's status still showing
    /// (owner report 2026-10-14). A pass that finishes after such a save
    /// lets the next poll decide again at once.
    @ObservationIgnored private var matchmakingDecisionSettingsGeneration = 0
    /// The sequence of the index snapshot shown (`assignIndex`).
    @ObservationIgnored private var shownIndexSequence: UInt64 = 0
    /// The last pass outcome written to the protocol log by an automatic
    /// pass, so an unchanged "nobody fits" isn't logged every retry.
    private var lastLoggedAutomaticMatchmakingOutcome: String?
    /// When the online-bots list was last asked for, answered or not, so a
    /// failing fetch isn't retried every poll.
    private var onlineBotsRequestedAt: Date?
    /// The online-bots fetch under way, if any — the one record that a fetch
    /// is in flight. Everything that wants the list (the Challenge sheet,
    /// the poll loop's matchmaking refresh, a matchmaking pass) joins this
    /// fetch rather than starting a second one, and a matchmaking pass that
    /// finds it under way waits for it. A pass that skipped a fetch in
    /// flight would decide without a list: the first pass after going Online
    /// starts on the same poll as the first fetch, so it would always find
    /// none. Not tied to a runtime: the list outlives going offline, and the
    /// sheet fetches while offline too.
    private var onlineBotsRefresh: Task<Void, Never>?
    /// What the players DCM's pending challenges wait on are doing, read
    /// from `GET /api/users/status` while any challenge is pending
    /// (`refreshPendingOpponentStatusesIfDue`), for the Overview's rows.
    private(set) var pendingOpponentStatuses = LichessBotPendingOpponentStatuses()
    /// The status read under way, so the poll loop starts at most one.
    private var pendingOpponentStatusRefresh: Task<Void, Never>?
    /// The Live tab's single-game choice; nil means "Auto": follow a game
    /// (`autoFollowedGameID`).
    /// Remembered across launches (a specific game shows again only while it
    /// is listed).
    var focusedGameID: String? {
        didSet {
            defaults.set(focusedGameID, forKey: Self.focusedGameIDKey)
            if focusedGameID != nil {
                // The operator's pick outranks following; a hold would only
                // move a view nobody is following.
                cancelAutoFollowHold()
            } else if oldValue != nil {
                // Back to "Auto": follow the preferred live game now, not
                // whatever was followed before the pick.
                cancelAutoFollowHold()
                autoFollowedGameID = preferredLiveGameID
            }
        }
    }
    /// The game the single view follows while the operator hasn't picked
    /// one: a game in progress chosen by `LichessBotAutoFollowChoice` (a
    /// human game before bot games, otherwise the first started), kept on
    /// screen for
    /// `finishedGameHoldDuration` after it ends before moving to the next
    /// live game, so the view doesn't jump the instant a game finishes.
    private(set) var autoFollowedGameID: String?
    /// The hold on a finished followed game: which game, and a token that
    /// identifies this hold, so a stale hold's timer never moves the view.
    private var autoFollowHold: (gameID: String, token: UUID, task: Task<Void, Never>)?
    /// How long the single view stays on a followed game after it ends.
    nonisolated static let finishedGameHold: Duration = .seconds(8)
    private let finishedGameHoldDuration: Duration
    /// The longest shutdown waits for challenge sends in flight and for the
    /// withdrawals of our unanswered challenges: one urgent request's idle
    /// timeout, so a single stalled withdrawal times out on its own first.
    static let challengeWithdrawalShutdownLimit: Duration = .seconds(LichessBotRequestTimeouts.urgentIdle)
    private let challengeWithdrawalShutdownLimit: Duration
    /// How often shutdown checks whether challenge sends are still in flight.
    private static let outstandingChallengeTrafficPollInterval: Duration = .milliseconds(50)
    /// The clock the live grid's order and tile phases are computed at.
    /// It advances only when a finished game's position hold or result
    /// highlight ends, so each change is one observable step the grid
    /// animates, rather than a continuously ticking value.
    private(set) var gridClock = Date()
    /// The pending wake-up that next advances `gridClock`.
    private var gridClockTask: Task<Void, Never>?
    /// The Live tab's Single / Grid choice, remembered across launches.
    var showsGrid = false {
        didSet { defaults.set(showsGrid, forKey: Self.showsGridKey) }
    }
    /// The Settings tab the operator last picked, remembered across
    /// launches as a convenience. The Settings view records only the
    /// operator's own picks here; the tab it selects by itself (Account,
    /// when the token check finds no token) is not remembered.
    var rememberedSettingsTab: LichessBotSettingsTab = .games {
        didSet { defaults.set(rememberedSettingsTab.rawValue, forKey: Self.rememberedSettingsTabKey) }
    }
    private static let focusedGameIDKey = "lichessBot.live.focusedGameID"
    private static let showsGridKey = "lichessBot.live.showsGrid"
    private static let rememberedSettingsTabKey = "lichessBot.settings.tab"

    // MARK: - Configuration

    let dataDirectory: LichessBotDataDirectory
    private let defaults: UserDefaults
    private let tokenStore = LichessBotTokenStore()
    /// Everything on disk except game journals and filing: index, protocol
    /// log, player notes, Keychain, the instance lock.
    private let fileQueue = LichessBotFileQueue()
    /// The Record card's statistics, computed on their own queue from each
    /// new games index, and the panel's remembered selections
    /// (`LICHESS_BOT_RECORD_STATS_PLAN.md` §4.3).
    let recordStatistics: LichessBotRecordStatisticsPipeline
    /// Game journals and filing. Every game-stream line waits for its journal
    /// append, so this queue carries nothing else. One for the controller's
    /// whole life, shared by every runtime: a torn-down journal writer and a
    /// new one may both still be appending to the same live game's journal.
    private let journalQueue = LichessBotFileQueue(label: "drewschess.lichessbot.journals", qos: .userInitiated)
    private let modelProvider: any LichessBotModelProvider
    private let services: LichessBotControllerServices
    let protocolLog: LichessBotProtocolLog
    /// The challenge log and its ledger (challenge-log plan §3.4). Every
    /// challenge fact goes through `recordChallengeEvent`, its one funnel.
    let challengeLogRecorder: LichessBotChallengeLogRecorder
    /// Decides each game's origin while the bot follows it (§3.5).
    @ObservationIgnored private var gameOriginResolver = LichessBotGameOriginResolver()
    /// Decides, once per game, whether a new human game from an accepted
    /// challenge sounds its alert (`LichessBotGameStartAlertTracker`).
    @ObservationIgnored private var gameStartAlertTracker = LichessBotGameStartAlertTracker()
    /// Plays the game-start alerts, repeats one after another.
    @ObservationIgnored private let gameStartAlertPlayer = LichessBotRepeatingSoundPlayer()
    /// Past challenges rebuilt from the protocol log (§3.7); nil until built
    /// or read back.
    private(set) var challengeHistory: LichessBotChallengeReconstruction?
    /// The rebuild's state, for the Challenge Log window.
    private(set) var challengeHistoryStatus: ChallengeHistoryStatus = .notBuilt
    /// `challengeHistory`'s rows by challenge id, rebuilt with it.
    @ObservationIgnored private var challengeHistoryLookup: LichessBotReconstructedChallengeLookup?
    /// What every game shows for how it began, by game id (§3.6): the one
    /// map views read, recomputed whenever the index, the challenge log or
    /// the rebuilt history changes.
    private(set) var originsByGameID: [String: LichessBotGameOriginDisplay] = [:] {
        didSet {
            // The Record card's origin breakdown reads the same resolver
            // (record stats plan §11 D1), never the raw row field.
            recordStatistics.originsChanged(originsByGameID.mapValues(\.category))
        }
    }
    /// How many times every game's origin was resolved, for tests that
    /// check a challenge fact resolves them only when it can change one.
    @ObservationIgnored private(set) var gameOriginRefreshCount = 0
    /// The live log's cutoff the origins were last resolved against.
    @ObservationIgnored private var originsResolvedWithCutoff: Date?
    /// The indexed games' ids, kept with the index, so a challenge fact
    /// finds whether it names a game without walking every row.
    @ObservationIgnored private var indexedGameIDs: Set<String> = []
    /// Games whose record and challenge log disagree about the origin,
    /// already logged (once per game per launch).
    @ObservationIgnored private var loggedOriginDisagreements: Set<String> = []
    /// Games whose journal holds entries failed writes left in memory
    /// (`LichessBotJournalWriter`), each with the task retrying them.
    @ObservationIgnored private var heldJournalRetries: [String: Task<Void, Never>] = [:]
    private var nextAlarmID = 0

    // MARK: - Runtime

    private struct Runtime {
        let client: LichessBotAPIClient
        let manager: LichessBotSessionManager
        let slots: LichessBotModelSlots
        let reconciler: LichessBotReconciler
        let recordStore: LichessBotRecordStore
        let journal: LichessBotJournalWriter
        let lock: LichessBotInstanceLock
        let continuation: AsyncStream<LichessBotControllerEvent>.Continuation
        var tasks: [Task<Void, Never>]
        let sleepActivity: NSObjectProtocol
        let wakeObserver: NSObjectProtocol
    }

    private var runtime: Runtime?
    /// Bumped each time a runtime starts or stops. Work tied to one runtime
    /// (its event consumer, its poll loop) stops acting as soon as this
    /// moves on, so nothing queued by a torn-down runtime can change state.
    private var runtimeGeneration = 0
    /// Accepted challenges whose games haven't started, or whose game
    /// session is still being set up (from the manager). They hold slots,
    /// and a drain or quit waits for them like games in progress.
    private(set) var acceptedAwaitingStartIDs: Set<String> = []
    private var quitReplyPending = false
    /// The account-wide request gate (plan §5). One for the controller's
    /// lifetime — not one per runtime — so a 429 cooldown and the breaker's
    /// history survive going offline and back, and offline account calls
    /// share the same single flight.
    private let gate: LichessBotRequestGate
    /// Where gate events go while a runtime is up.
    private let gateEventSink = SyncBox<AsyncStream<LichessBotControllerEvent>.Continuation?>(nil)
    /// What is stopping new games, and until when: a 429 or a circuit
    /// breaker (`LICHESS_BOT_CIRCUIT_BREAKERS_PLAN.md`). Games in progress
    /// are never touched by a hold. Outlives going offline and back, except
    /// the holds only the operator ends, which going online ends.
    private(set) var newGameHolds = LichessBotNewGameHolds()
    /// The circuit breakers' counts (thresholds from the settings in force).
    private var lostOnTimeBreaker: LichessBotLostOnTimeBreaker
    private var movePostFailureBreaker: LichessBotEventRateBreaker
    private var reconnectStormBreaker: LichessBotEventRateBreaker
    /// Event streams opened since going online; every one after the first
    /// is a reconnect.
    private var eventStreamOpensSinceOnline = 0
    /// The latest settings save's push of the rate-limit policy to the gate.
    private var rateLimitPolicyPush: Task<Void, Never>?
    /// The operator (or "Play one game") asked to stop taking games: the bot
    /// goes offline once they finish. A rate-limit hold alone does not.
    private var drainRequested = false

    init(
        modelProvider: any LichessBotModelProvider,
        defaults: UserDefaults = .standard,
        dataDirectory: LichessBotDataDirectory = .standard,
        services: LichessBotControllerServices,
        finishedGameHold: Duration = LichessBotController.finishedGameHold,
        challengeWithdrawalShutdownLimit: Duration = LichessBotController.challengeWithdrawalShutdownLimit,
        postGameChatFetchDelays: [Duration] = LichessBotController.postGameChatFetchDelays
    ) {
        self.challengeWithdrawalShutdownLimit = challengeWithdrawalShutdownLimit
        self.modelProvider = modelProvider
        self.defaults = defaults
        self.recordStatistics = LichessBotRecordStatisticsPipeline(defaults: defaults)
        self.dataDirectory = dataDirectory
        self.services = services
        self.finishedGameHoldDuration = finishedGameHold
        self.postGameChatFetchSchedule = postGameChatFetchDelays
        let fileQueue = self.fileQueue
        self.protocolLog = LichessBotProtocolLog(directory: dataDirectory, fileQueue: fileQueue) { error in
            SessionLogger.shared.log("[ALARM] LICHESS-BOT protocol log write failed: \(error.localizedDescription)")
        }
        self.challengeLogRecorder = LichessBotChallengeLogRecorder(
            directory: dataDirectory, fileQueue: fileQueue, systemCalls: .system, clock: { Date() })
        let loadedSettings: LichessBotSettings
        do {
            let loaded = try LichessBotSettingsStore.loadReporting(from: defaults)
            loadedSettings = loaded.settings
            if !loaded.filledFromDefaults.isEmpty {
                SessionLogger.shared.log("[LICHESS-BOT] settings: saved settings predate \(loaded.filledFromDefaults.count) field(s); using today's defaults for: \(loaded.filledFromDefaults.joined(separator: ", "))")
            }
            if !loaded.carriedForward.isEmpty {
                SessionLogger.shared.log("[LICHESS-BOT] settings: carried saved value(s) into the fields that replaced them: \(loaded.carriedForward.joined(separator: "; "))")
            }
            if !loaded.ignoredSavedKeys.isEmpty {
                SessionLogger.shared.log("[LICHESS-BOT] settings: ignoring saved field(s) that no longer exist: \(loaded.ignoredSavedKeys.joined(separator: ", "))")
            }
        } catch {
            loadedSettings = LichessBotSettings()
            settingsError = error.localizedDescription
        }
        settings = loadedSettings
        lostOnTimeBreaker = Self.makeLostOnTimeBreaker(loadedSettings.breakers)
        movePostFailureBreaker = Self.makeEventRateBreaker(loadedSettings.breakers.movePostFailures)
        reconnectStormBreaker = Self.makeEventRateBreaker(loadedSettings.breakers.reconnectStorm)
        showsGrid = defaults.bool(forKey: Self.showsGridKey)
        focusedGameID = defaults.string(forKey: Self.focusedGameIDKey)
        if let savedTab = defaults.string(forKey: Self.rememberedSettingsTabKey) {
            if let tab = LichessBotSettingsTab(rawValue: savedTab) {
                rememberedSettingsTab = tab
            } else {
                SessionLogger.shared.log("[LICHESS-BOT] settings: ignoring the remembered Settings tab \"\(savedTab)\", which no longer exists; opening on the default tab")
            }
        }
        let log = protocolLog
        let sink = gateEventSink
        gate = LichessBotRequestGate(
            time: LichessBotSystemTimeSource(),
            rateLimitPolicy: Self.rateLimitPolicy(loadedSettings)
        ) { event in
            log.record(LichessBotController.kind(of: event), LichessBotController.describe(event))
            sink.value?.yield(.gate(event))
        }
        challengeLogRecorder.onRecorded = { [weak self] event in
            self?.challengeFactRecorded(event)
            self?.refreshGameOrigins(after: event)
            self?.refreshChallengeOutcomeLog()
        }
        challengeLogRecorder.onLoaded = { [weak self] in
            self?.decideWaitingGameOrigins()
            self?.refreshGameOrigins()
            self?.refreshChallengeOutcomeLog()
        }
        challengeLogRecorder.alarmSink = { [weak self] text in
            if let self {
                self.raiseAlarm(text)
            } else {
                SessionLogger.shared.log("[ALARM] LICHESS-BOT \(text)")
            }
        }
    }

    /// The configured account id. Lichess ids are lowercase.
    private var accountID: String {
        settings.connection.expectedAccountID.lowercased()
    }

    /// Our account id, for views that key data by it (a crosstable).
    var botAccountID: String {
        accountID
    }

    /// An error's text, safe to show and log (plan §10.3).
    private nonisolated static func safeDescription(_ error: Error) -> String {
        LichessBotRedaction.redact(error.localizedDescription)
    }

    // MARK: - Derived

    var isRunning: Bool {
        runtime != nil
    }

    /// The status text while going online: the step in flight, or
    /// "Cancelling…" after Go Offline was pressed. Nil when not Connecting.
    var goingOnlineStatusText: String? {
        guard connection == .connecting else { return nil }
        if goingOnlineCancelRequested {
            return "Cancelling…"
        }
        return goingOnlineStep?.text
    }

    /// Go Offline is possible: the bot is running, or going online (which
    /// it cancels).
    var canGoOffline: Bool {
        isRunning || connection == .connecting
    }

    /// Games in progress, or accepted and about to start.
    var hasGamesInPlay: Bool {
        !activeGameIDs.isEmpty || !acceptedAwaitingStartIDs.isEmpty
    }

    var gamesInProgress: [LichessBotLiveGame] {
        games.filter { activeGameIDs.contains($0.id) }
    }

    /// The game the single-game view shows: the operator's pick if it still
    /// exists, otherwise the followed game (a game in progress, a human game
    /// first, held on screen for a while after it ends), otherwise the
    /// first game in progress, otherwise the most recent game (plan §14.3a).
    var displayedGame: LichessBotLiveGame? {
        if let focusedGameID, let game = listedGame(focusedGameID) {
            return game
        }
        if let autoFollowedGameID, let game = listedGame(autoFollowedGameID) {
            return game
        }
        return gamesInProgress.first ?? games.last
    }

    /// The games still being played, in start order, as the follow rule
    /// sees them. A game whose final state has arrived is finished even
    /// while its session winds down, so it is left out. A game whose
    /// opponent isn't known yet counts as not human
    /// (`LichessBotLiveGame.opponentIsHuman`); once its `gameFull` arrives,
    /// the next update sees its real kind.
    private var autoFollowCandidates: [LichessBotAutoFollowChoice.Candidate] {
        gamesInProgress.filter { !$0.isFinished }.map { LichessBotAutoFollowChoice.Candidate(id: $0.id, isHuman: $0.opponentIsHuman) }
    }

    /// The live game to follow when none is followed: a human game first.
    private var preferredLiveGameID: String? {
        LichessBotAutoFollowChoice.initial(among: autoFollowCandidates)
    }

    /// Keep the followed game current. With none (or one no longer listed),
    /// follow the preferred live game. While the followed game is live, a
    /// human game may take the view from a bot game
    /// (`LichessBotAutoFollowChoice.next`). When the followed game has
    /// finished, start one hold; when it ends, the view moves on to the
    /// preferred live game. Called after every change to the games list or
    /// a game's state (including the `gameFull` that names the opponent).
    private func updateAutoFollow() {
        refreshGridClock()
        guard let followedID = autoFollowedGameID, let followed = listedGame(followedID) else {
            cancelAutoFollowHold()
            let next = preferredLiveGameID
            if autoFollowedGameID != next {
                autoFollowedGameID = next
            }
            return
        }
        if !followed.isFinished {
            // A live game is never held, so there is no hold to cancel.
            let next = LichessBotAutoFollowChoice.next(
                following: LichessBotAutoFollowChoice.Candidate(id: followedID, isHuman: followed.opponentIsHuman),
                among: autoFollowCandidates
            )
            if next != followedID {
                autoFollowedGameID = next
            }
            return
        }
        // A finished game being held stays until its hold ends, even if a
        // human game starts meanwhile: the hold is short, and it exists so
        // the operator sees how the game ended.
        guard autoFollowHold?.gameID != followedID else { return }
        cancelAutoFollowHold()
        if let focusedGameID, listedGame(focusedGameID) != nil {
            // The operator's pick is on screen: nothing to hold.
            autoFollowedGameID = preferredLiveGameID
            return
        }
        let token = UUID()
        let hold = finishedGameHoldDuration
        let task = Task { [weak self] in
            do {
                try await Task.sleep(for: hold)
            } catch {
                return
            }
            self?.endAutoFollowHold(token: token)
        }
        autoFollowHold = (followedID, token, task)
    }

    /// The hold with this token is over: follow the preferred live game,
    /// unless the hold was replaced or canceled meanwhile.
    private func endAutoFollowHold(token: UUID) {
        guard let hold = autoFollowHold, hold.token == token else { return }
        autoFollowHold = nil
        guard autoFollowedGameID == hold.gameID else { return }
        autoFollowedGameID = preferredLiveGameID
        // The finished game may have been kept only for the hold.
        pruneFinishedGames()
    }

    private func cancelAutoFollowHold() {
        autoFollowHold?.task.cancel()
        autoFollowHold = nil
    }

    /// The live grid's order, from `LichessBotGridOrdering` at `gridClock`.
    /// Used by the grid only; the single view's follow logic is separate.
    var gridOrderedGames: [LichessBotLiveGame] {
        let entries = games.map { LichessBotGridOrdering.Entry(id: $0.id, startedAt: $0.startedAt, finishedAt: $0.finishedAt) }
        return LichessBotGridOrdering.orderedIndices(entries, now: gridClock).map { games[$0] }
    }

    /// Advance `gridClock` if a position hold or result highlight has ended
    /// since it was last set, and schedule the next advance for the moment
    /// the next one ends. Rescheduling on every games change keeps exactly
    /// one wake-up pending, and none when no finished game is within its
    /// windows, so nothing polls.
    private func refreshGridClock() {
        gridClockTask?.cancel()
        gridClockTask = nil
        let now = Date()
        let finishTimes = games.compactMap(\.finishedAt)
        if LichessBotGridOrdering.hasTransition(finishTimes: finishTimes, since: gridClock, through: now) {
            gridClock = now
        }
        guard let next = LichessBotGridOrdering.nextTransition(finishTimes: finishTimes, after: now) else { return }
        let delay = Duration.milliseconds(Int64((next.timeIntervalSince(now) * 1000).rounded(.up)))
        gridClockTask = Task { [weak self] in
            do {
                try await Task.sleep(for: delay)
            } catch {
                // Canceled: a newer schedule replaced this one.
                return
            }
            self?.refreshGridClock()
        }
    }

    var hasChallengeScope: Bool {
        if case .saved(let info) = tokenState {
            return info.scopeList.contains("challenge:write")
        }
        return false
    }

    /// Our record against a player with a Lichess account, from the
    /// finished-games index; a player DCM hasn't played has an empty record.
    func headToHead(against opponentID: String) -> LichessBotHeadToHead {
        recordsByOpponent[opponentID.lowercased()] ?? LichessBotHeadToHead()
    }

    /// Every filed game against one opponent, from the finished-games index,
    /// newest first; the per-opponent detail window's source of truth
    /// (plan §14.3c). A player DCM hasn't played returns no games.
    func games(againstOpponent opponentID: String) -> [LichessBotGameSummary] {
        let id = opponentID.lowercased()
        return (index?.rows ?? []).filter { $0.opponentID?.lowercased() == id }
    }

    // MARK: - Settings

    /// Apply new settings. Invalid settings are rejected whole (plan §12.1).
    func updateSettings(_ newSettings: LichessBotSettings) throws {
        try LichessBotSettingsStore.save(newSettings, to: defaults)
        apply(newSettings)
    }

    /// The operator's explicit reset after unreadable saved settings.
    func resetSettings() throws {
        try LichessBotSettingsStore.reset(in: defaults)
        apply(LichessBotSettings())
    }

    /// Make saved settings the ones in force: the UI's copy, the running
    /// bot's copy, and the request gate's breaker window.
    private func apply(_ newSettings: LichessBotSettings) {
        let accountChanged = newSettings.connection.expectedAccountID.lowercased() != accountID
        if newSettings.matchmaking != settings.matchmaking || newSettings.challenge != settings.challenge {
            matchmakingDecisionSettingsGeneration += 1
            // A pass under way holds the schedule (`.distantFuture`) and
            // reschedules itself when it reports; otherwise the next poll
            // decides under the new settings.
            if nextAutomaticMatchmakingPassAt != .distantFuture {
                nextAutomaticMatchmakingPassAt = .distantPast
            }
        }
        settings = newSettings
        settingsError = nil
        settingsBox?.value = newSettings
        let gate = self.gate
        let policy = Self.rateLimitPolicy(newSettings)
        // Chained, so two quick saves reach the gate in the order made.
        let previousPush = rateLimitPolicyPush
        rateLimitPolicyPush = Task {
            await previousPush?.value
            await gate.setRateLimitPolicy(policy)
        }
        let breakers = newSettings.breakers
        lostOnTimeBreaker.update(count: breakers.lostOnTime.count, windowGames: breakers.lostOnTime.windowGames)
        movePostFailureBreaker.update(count: breakers.movePostFailures.count, windowMinutes: breakers.movePostFailures.windowMinutes)
        reconnectStormBreaker.update(count: breakers.reconnectStorm.count, windowMinutes: breakers.reconnectStorm.windowMinutes)
        if accountChanged {
            // The token status and account shown belong to the previous id.
            tokenState = .unknown
            account = nil
            Task { await refreshTokenState() }
        }
    }

    // MARK: - Token and account (plan §12.2)

    /// Read the Keychain and, if a token is stored, verify it with Lichess.
    func refreshTokenState() async {
        let token: String?
        do {
            token = try await readToken()
        } catch {
            tokenState = .error(Self.safeDescription(error))
            return
        }
        guard let token else {
            tokenState = .none
            return
        }
        await verify(token: token, saveOnSuccess: false)
    }

    /// Check a pasted token and, if it belongs to the configured account and
    /// carries `bot:play`, store it in the Keychain.
    func submitToken(_ rawToken: String) async {
        let token = rawToken.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !token.isEmpty else {
            tokenState = .error("The token is empty")
            return
        }
        await verify(token: token, saveOnSuccess: true)
    }

    func removeToken() async {
        let store = tokenStore
        let accountID = self.accountID
        do {
            try await fileQueue.run {
                try store.delete(account: accountID)
            }
            tokenState = .none
            account = nil
            protocolLog.record(.account, "token removed")
        } catch {
            tokenState = .error(Self.safeDescription(error))
        }
    }

    /// The stored token, read off the main actor (Keychain calls block).
    private func readToken() async throws -> String? {
        let read = services.readToken
        let accountID = self.accountID
        return try await fileQueue.run {
            try read(accountID)
        }
    }

    /// Whether the guarded BOT upgrade may be offered: a verified token for
    /// an account that is not yet a BOT and has played no games.
    var canUpgradeToBot: Bool {
        guard case .saved = tokenState, let account, !account.isBot, let count = account.count else { return false }
        return count.all == 0
    }

    /// `POST /api/bot/account/upgrade` — irreversible. Only the guarded
    /// Settings flow calls this, after the operator typed the confirmation.
    func upgradeToBot() async {
        guard canUpgradeToBot else {
            raiseAlarm("BOT upgrade refused: the account must have played no games and not already be a BOT")
            return
        }
        do {
            let client = try await accountClient()
            try await client.upgradeToBot()
            protocolLog.record(.account, "account upgraded to BOT")
            account = try await client.account()
        } catch {
            raiseAlarm("BOT upgrade failed: \(Self.safeDescription(error))")
        }
    }

    private func verify(token: String, saveOnSuccess: Bool) async {
        tokenState = .checking
        let expected = accountID
        do {
            let client = try makeClient(token: token)
            guard let info = try await client.testToken() else {
                tokenState = .error("Lichess reports this token as invalid or revoked")
                return
            }
            guard info.userId == expected else {
                tokenState = .error("This token belongs to \(info.userId), not \(expected)")
                return
            }
            guard info.scopeList.contains("bot:play") else {
                tokenState = .error("This token lacks the bot:play scope (it has: \(info.scopes.isEmpty ? "none" : info.scopes))")
                return
            }
            if let expires = info.expires, Date(timeIntervalSince1970: Double(expires) / 1000) <= Date() {
                tokenState = .error("This token has expired")
                return
            }
            if saveOnSuccess {
                let store = tokenStore
                try await fileQueue.run {
                    try store.save(token: token, account: expected)
                }
                protocolLog.record(.account, "token saved", fields: ["scopes": info.scopes])
            }
            account = try await client.account()
            tokenState = .saved(info)
        } catch {
            tokenState = .error(Self.safeDescription(error))
        }
    }

    /// A client for account calls outside the game loop: the runtime's own
    /// while online, otherwise one for the stored token. Either way it goes
    /// through the controller's one request gate.
    private func accountClient() async throws -> LichessBotAPIClient {
        if let runtime {
            return runtime.client
        }
        guard let token = try await readToken() else {
            throw LichessBotControllerError.noToken
        }
        return try makeClient(token: token)
    }

    private func makeClient(token: String) throws -> LichessBotAPIClient {
        let log = protocolLog
        return LichessBotAPIClient(
            baseURL: try LichessBotAPIClient.lichessBaseURL(),
            token: token,
            transport: services.makeTransport(),
            gate: gate,
            onRequest: { record in log.record(.request, Self.describe(record)) }
        )
    }

    // MARK: - Going online and offline (plan §13)

    /// Go online. With `oneGame`, take one game and then go offline (plan
    /// §7.1).
    func goOnline(oneGame: Bool = false) async {
        switch connection {
        case .offline, .error:
            break
        case .connecting, .online, .draining:
            return
        }
        guard !isShutDown else {
            connection = .error("The bot has shut down")
            SessionLogger.shared.log("[ALARM] LICHESS-BOT going online refused: the bot has shut down")
            return
        }
        if let settingsError {
            connection = .error("Settings: \(settingsError)")
            return
        }
        connection = .connecting
        goingOnlineAttempt += 1
        services.prefetchModelHeaders()
        goingOnlineCancelRequested = false
        goingOnlineStep = .loadingPlayerNotes
        defer {
            goingOnlineStep = nil
            goingOnlineCancelRequested = false
        }
        oneGameRequested = oneGame
        drainRequested = false
        // Going online is the operator's resume after a breaker that waits
        // for it; dated holds still running (a 429's) stay.
        for reason in newGameHolds.operatorWentOnline() + newGameHolds.expire(now: Date()) {
            protocolLog.record(.lifecycle, "new-games hold over: \(reason.label)")
            SessionLogger.shared.log("[LICHESS-BOT] new-games hold over: \(reason.label)")
        }
        // Every breaker counts from going online: the operator's resume, and
        // a new runtime's events say nothing about the last one's.
        lostOnTimeBreaker = Self.makeLostOnTimeBreaker(settings.breakers)
        movePostFailureBreaker = Self.makeEventRateBreaker(settings.breakers.movePostFailures)
        reconnectStormBreaker = Self.makeEventRateBreaker(settings.breakers.reconnectStorm)
        eventStreamOpensSinceOnline = 0
        // The running bot consults the player notes (favorites, bot limits,
        // decline cool-downs) and records into them and the challenge-outcome
        // log. The bot window loads both when it opens, but the bot can go
        // online from the status chip without that window ever opening.
        if playerNotes == nil {
            await loadPlayerNotes()
        }
        if challengeOutcomeLog == nil {
            await loadChallengeOutcomes()
        }
        if challengeLedger == nil {
            await loadChallengeLog()
        }
        do {
            try await startRuntime(oneGame: oneGame)
            // A shutdown while the runtime started found no runtime to stop.
            if isShutDown {
                tearDownRuntime(reason: "the bot shut down while going online")
                oneGameRequested = false
                connection = .error("The bot has shut down")
                SessionLogger.shared.log("[ALARM] LICHESS-BOT shut down while going online; the new runtime was stopped")
                return
            }
            // Something may have stopped the new runtime while it started.
            guard connection == .connecting, runtime != nil else { return }
            // A dated hold (a 429's, a breaker's) outlives going offline and
            // back (plan §5.4).
            connection = newGameHolds.isHolding ? .draining : .online
            // A breaker that waits for the operator tripped while going
            // online found no runtime to drain; drain now.
            if newGameHolds.requiresOperator {
                await drain()
            }
            protocolLog.record(.lifecycle, oneGame ? "online (one game)" : "online")
            SessionLogger.shared.log("[LICHESS-BOT] online\(oneGame ? " (one game)" : "") as \(accountID)")
            for failure in HardwareInfo.current.readFailures {
                SessionLogger.shared.log("[LICHESS-BOT] hardware fact unavailable for chat replies: \(failure)")
            }
        } catch LichessBotControllerError.goingOnlineCancelled(let step) {
            tearDownRuntime()
            oneGameRequested = false
            connection = .offline
            protocolLog.record(.lifecycle, "going online cancelled by the operator (\(step.logText))")
            SessionLogger.shared.log("[LICHESS-BOT] going online cancelled by the operator (\(step.logText))")
        } catch LichessBotControllerError.shutDownWhileGoingOnline {
            tearDownRuntime(reason: "the bot shut down while going online")
            oneGameRequested = false
            connection = .error("The bot has shut down")
            SessionLogger.shared.log("[ALARM] LICHESS-BOT shut down while going online; going online stopped")
        } catch {
            tearDownRuntime()
            oneGameRequested = false
            let text = Self.safeDescription(error)
            connection = .error(text)
            protocolLog.record(.lifecycle, "going online failed: \(text)")
            SessionLogger.shared.log("[ALARM] LICHESS-BOT going online failed: \(text)")
        }
    }

    // MARK: - Post-game chat

    /// When to fetch a finished game's chat. Lichess closes the game stream
    /// right after the final state, so chat after that (an opponent's "gg")
    /// arrives only through `GET /api/bot/game/{id}/chat`.
    nonisolated static let postGameChatFetchDelays: [Duration] = [.seconds(60), .seconds(300)]
    /// This controller's fetch delays: `postGameChatFetchDelays`, or a
    /// shorter schedule a test passes in.
    private let postGameChatFetchSchedule: [Duration]

    /// Finished games whose filing waits for their last post-game chat
    /// fetch, so everything fetched reaches the record (a filed journal
    /// takes no more lines). A drain (including going offline) files them
    /// at once instead; a quit or a failure stops the reconciler with the
    /// runtime, so their journals are left to `recoverLeftoverJournals` the
    /// next time the bot goes online.
    private var gamesAwaitingPostGameChat: Set<String> = []

    /// Finished games handed to filing before their chat fetches ran (a
    /// drain doesn't wait for them). Their remaining fetches are skipped,
    /// and say so: lines fetched for a filed game could not be kept.
    private var gamesFiledBeforeTheirChatFetches: Set<String> = []

    // MARK: - Games left from the last run

    /// Games an earlier run left in `InProgress/` whose journal records no
    /// finish (it stopped with them running), or whose journal can't be
    /// read, found at launch while the bot is offline. Any still live on
    /// Lichess runs on DCM's clock until the bot goes online and resumes
    /// it; the status chip says so.
    private(set) var leftoverGamesFromLastRun: [String] = []
    /// Games an earlier run finished but left in `InProgress/`, found at
    /// launch while the bot is offline. A quit doesn't wait for a finished
    /// game's post-game chat fetches, so ordinary quits leave these; nothing
    /// is at stake, and going online files them (launch recovery). The
    /// status chip counts them apart from the unfinished ones.
    private(set) var finishedGamesAwaitingFilingFromLastRun: [String] = []
    private var leftoverJournalsChecked = false

    /// Whether the bot is offline (or stopped in Error) — not going online,
    /// online or draining.
    private var isOfflineOrError: Bool {
        switch connection {
        case .offline, .error:
            return true
        case .connecting, .online, .draining:
            return false
        }
    }

    /// Look once, at launch, for journals an earlier run left, and say so
    /// (status chip, session log, and an alarm for any game that may still
    /// be live). Called from the main window's status chip, which exists
    /// only in a GUI run: the controller itself is also created for
    /// command-line runs, which must not report this.
    ///
    /// Each journal is read for the finish it recorded. One that recorded a
    /// finish is a game the last run finished but hadn't filed yet; one
    /// with no finish may be running on Lichess on DCM's clock; one that
    /// can't be read could be either, and its alarm names why.
    ///
    /// Going online resumes or files these games itself and clears the
    /// report, so a report is dropped if going online began before or while
    /// it was computed: `goOnline` leaves Offline/Error before its first
    /// suspension, and every runtime start bumps `runtimeGeneration`.
    func noteLeftoverJournalsAtLaunch() async {
        guard !leftoverJournalsChecked else { return }
        leftoverJournalsChecked = true
        guard isOfflineOrError else { return }
        let generationAtStart = runtimeGeneration
        func stillOffline() -> Bool { runtimeGeneration == generationAtStart && isOfflineOrError }
        let store = LichessBotRecordStore(directory: dataDirectory, journalQueue: journalQueue, indexQueue: fileQueue, ourAccountID: accountID)
        let leftovers: [String]
        do {
            leftovers = try await store.inProgressGameIDs()
        } catch {
            raiseAlarm("Checking for games left from the last run failed: \(Self.safeDescription(error))")
            return
        }
        guard stillOffline(), !leftovers.isEmpty else { return }
        var unfinished: [String] = []
        var finished: [String] = []
        var unreadable: [(gameID: String, reason: String)] = []
        for gameID in leftovers {
            do {
                if try await store.journalFinishedStatus(gameID: gameID) == nil {
                    unfinished.append(gameID)
                } else {
                    finished.append(gameID)
                }
            } catch {
                unreadable.append((gameID: gameID, reason: Self.safeDescription(error)))
            }
            guard stillOffline() else { return }
        }
        leftoverGamesFromLastRun = (unfinished + unreadable.map(\.gameID)).sorted()
        finishedGamesAwaitingFilingFromLastRun = finished
        if !finished.isEmpty {
            SessionLogger.shared.log("[LICHESS-BOT] the last run finished \(finished.count) game(s) but didn't file them (\(finished.joined(separator: ", "))); going online files them")
        }
        if !unfinished.isEmpty {
            raiseAlarm("The last run left \(unfinished.count) game(s) not filed with no finish recorded (\(unfinished.joined(separator: ", "))). Any still live on Lichess is running on DCM's clock: go online to resume it.")
        }
        for game in unreadable {
            raiseAlarm("The last run left game \(game.gameID) not filed, and its journal can't be read, so DCM can't tell whether it finished: \(game.reason). If it is still live on Lichess it is running on DCM's clock: go online to resume it.")
        }
    }

    /// Whether this game's filing waits for its post-game chat: the
    /// reconciler leaves it alone until `fileAfterPostGameChat` hands it over.
    private func isAwaitingPostGameChat(_ gameID: String) -> Bool {
        gamesAwaitingPostGameChat.contains(gameID)
    }

    /// Delays between attempts to write a game's held journal entries: a
    /// full disk is usually cleared by hand, so the wait grows to a minute.
    private static let heldJournalRetryBackoff: [Duration] = [.seconds(5), .seconds(10), .seconds(20), .seconds(40), .seconds(60)]

    /// Keep trying to write the journal entries failed writes left held for
    /// a game, until they are written (by this task or by the game's next
    /// append) or the runtime ends. The game counts as having a live filing
    /// owner meanwhile, so it isn't filed from a journal missing them; once
    /// they are written it is handed to the reconciler, which leaves it to
    /// any other owner still holding it (a session, or the post-game chat).
    private func retryHeldJournalEntries(_ gameID: String) {
        guard heldJournalRetries[gameID] == nil, let journal = runtime?.journal else { return }
        let generationAtStart = runtimeGeneration
        heldJournalRetries[gameID] = Task {
            var attempt = 0
            while true {
                let delay = Self.heldJournalRetryBackoff[min(attempt, Self.heldJournalRetryBackoff.count - 1)]
                do {
                    try await Task.sleep(for: delay)
                } catch {
                    break
                }
                guard runtimeGeneration == generationAtStart else { break }
                let held = journal.heldEntryCount(gameID: gameID)
                if held > 0 {
                    do {
                        try await journal.flushHeld(gameID: gameID)
                    } catch {
                        attempt += 1
                        protocolLog.record(.game, "journal entries held after failed writes still can't be written (\(held) held): \(error.localizedDescription)", gameID: gameID)
                        continue
                    }
                }
                protocolLog.record(.game, "journal caught up: the entries held after failed writes are written", gameID: gameID)
                if let reconciler = runtime?.reconciler {
                    await reconciler.enqueue(gameID: gameID)
                }
                break
            }
            if runtimeGeneration == generationAtStart {
                heldJournalRetries[gameID] = nil
            }
        }
    }

    private func schedulePostGameChatFetches(_ gameID: String) {
        let generationAtStart = runtimeGeneration
        let lastIndex = postGameChatFetchSchedule.count - 1
        for (index, delay) in postGameChatFetchSchedule.enumerated() {
            Task {
                do {
                    try await Task.sleep(for: delay)
                } catch {
                    return
                }
                guard runtimeGeneration == generationAtStart else { return }
                await fetchPostGameChat(gameID)
                if index == lastIndex {
                    fileAfterPostGameChat(gameID)
                }
            }
        }
    }

    /// Queue a game for filing now that its last post-game chat fetch is
    /// done (whether it found anything or failed).
    private func fileAfterPostGameChat(_ gameID: String) {
        guard gamesAwaitingPostGameChat.remove(gameID) != nil, let reconciler = runtime?.reconciler else { return }
        Task {
            await reconciler.enqueue(gameID: gameID)
        }
    }

    private func fetchPostGameChat(_ gameID: String) async {
        if gamesFiledBeforeTheirChatFetches.contains(gameID) {
            protocolLog.record(.game, "post-game chat not fetched: the game was filed without waiting for it while the bot went offline", gameID: gameID)
            return
        }
        guard let runtime, let game = games.first(where: { $0.id == gameID }) else {
            protocolLog.record(.game, "post-game chat not fetched: the game is no longer listed or the bot is offline", gameID: gameID)
            return
        }
        do {
            let fetched = try await runtime.client.gameChat(gameID: gameID)
            for line in game.unseenChatLines(in: fetched) {
                let event = LichessBotGameEvent.chatFetched(username: line.user, text: line.text)
                game.apply(event)
                await runtime.journal.gameEvent(gameID: gameID, event)
            }
        } catch {
            protocolLog.record(.anomaly, "post-game chat fetch failed: \(Self.safeDescription(error))", gameID: gameID)
        }
    }

    /// Stop accepting new games; go offline once running games finish.
    func drain() async {
        guard let runtime, connection == .online || connection == .draining else { return }
        drainRequested = true
        let manager = runtime.manager
        await manager.setAcceptingNewGames(false)
        guard self.runtime?.manager === manager, connection == .online || connection == .draining else { return }
        connection = .draining
        // Games waiting for their post-game chat fetch, or for a filing
        // delay, are filed now, so going offline doesn't wait for them.
        let reconciler = runtime.reconciler
        let waiting = gamesAwaitingPostGameChat
        gamesAwaitingPostGameChat = []
        gamesFiledBeforeTheirChatFetches.formUnion(waiting)
        for gameID in waiting {
            await reconciler.enqueue(gameID: gameID)
        }
        await reconciler.expediteUnattempted()
        protocolLog.record(.lifecycle, "draining")
        SessionLogger.shared.log("[LICHESS-BOT] draining (\(activeGameIDs.count) game(s) in progress)")
        finishIfDrained()
    }

    /// Go offline. With games in progress this drains and shows the
    /// "Finishing games" sheet instead (plan §13).
    func goOffline() async {
        guard let runtime else {
            // Going online can't be interrupted mid-step, so it stops at its
            // next step; Connecting ("Cancelling…") stays until then, so a
            // second Go Online can't race it for the instance lock.
            if connection == .connecting, !goingOnlineCancelRequested {
                goingOnlineCancelRequested = true
                SessionLogger.shared.log("[LICHESS-BOT] going online: the operator asked to cancel; stopping at the next step")
            }
            return
        }
        let manager = runtime.manager
        // The operator's queued picks go with the pending challenges (plan
        // §7.3 A); a drain alone would keep them.
        clearChallengeQueue(reason: "going offline")
        if hasGamesInPlay || !gamesAwaitingPostGameChat.isEmpty {
            if hasGamesInPlay {
                finishing = .goOffline
                services.openBotWindow(self)
            }
            // Draining stops new games and leaves Online, so a challenge
            // still being sent withdraws itself. Finished games still waiting
            // to be filed are filed by the drain (the reconciler stops with
            // the runtime), within the filing time limit.
            await drain()
            await withdrawPendingChallengesAfterDrain(manager: manager)
            return
        }
        // Stopping the runtime withdraws our unanswered challenges.
        stopRuntime(reason: "operator went offline")
    }

    /// After a drain, withdraw our unanswered challenges: one accepted while
    /// the bot finishes its games would start a game nobody plays. Going
    /// offline and quitting with games in progress both drain and then call
    /// this. If the drain already stopped the runtime, teardown withdrew
    /// them.
    private func withdrawPendingChallengesAfterDrain(manager: LichessBotSessionManager) async {
        for pending in pendingChallenges where self.runtime?.manager === manager {
            await cancelChallenge(id: pending.id)
        }
    }

    /// Resign the chosen games in progress (the finishing sheet's per-game
    /// choices); the others play on. A game that ended meanwhile is logged
    /// and skipped.
    func resign(gameIDs: [String]) async {
        guard let runtime else { return }
        protocolLog.record(.lifecycle, "resigning \(gameIDs.count) chosen game(s): \(gameIDs.joined(separator: ", "))")
        for gameID in gameIDs {
            await runtime.manager.resign(gameID: gameID)
        }
    }

    /// Abort one game in progress (the game tile's and game view's
    /// **Abort**, offered only while a side has yet to make its first
    /// move).
    func abortGame(id gameID: String) async {
        guard let runtime else {
            protocolLog.record(.lifecycle, "abort of game \(gameID) skipped: the bot is not running")
            return
        }
        protocolLog.record(.lifecycle, "aborting game \(gameID) (operator)")
        await runtime.manager.abort(gameID: gameID)
    }

    /// Resign every game in progress (the sheet's **Abort**, and Resign all).
    func resignAll() async {
        guard let runtime else { return }
        protocolLog.record(.lifecycle, "resign all (\(activeGameIDs.count) game(s))")
        await runtime.manager.resignAll()
    }

    /// The sheet's **Quit now** / abandon: stop at once. Games are
    /// abandoned; the opponents can claim after the timeout, and launch
    /// recovery reconciles them.
    func abandonAndStop() {
        protocolLog.record(.lifecycle, "abandoning \(activeGameIDs.count) game(s)")
        stopRuntime(reason: "operator abandoned running games")
        completeQuitIfPending(quit: true)
    }

    /// The sheet's **Cancel**: close it; the bot stays Draining.
    func cancelFinishing() {
        let purpose = finishing
        finishing = nil
        if purpose == .quit {
            completeQuitIfPending(quit: false)
        }
    }

    // MARK: - Quit (plan §13)

    /// `applicationShouldTerminate`: with games in play, drain, show the
    /// sheet, and quit when the games end; otherwise stop the runtime (if
    /// one is up) and quit once the bot has shut down. Only a launch that
    /// never used the bot quits at once.
    func applicationShouldTerminate() -> NSApplication.TerminateReply {
        guard let runtime else {
            // Offline. Going offline (or an error) started withdrawing our
            // unanswered challenges, and a challenge left standing can be
            // accepted into a game nobody plays; protocol-log, player-notes
            // and outcome-log writes may still be queued. The shutdown
            // waits for all of them. A launch that never went online or
            // loaded the bot's notes has none of that, and quits at once
            // rather than have the shutdown's own protocol-log line create
            // the data folder of someone who never used the bot.
            guard runtimeGeneration > 0 || playerNotes != nil || challengeOutcomeLog != nil || challengeLedger != nil else {
                return .terminateNow
            }
            quitReplyPending = true
            completeQuitIfPending(quit: true)
            return .terminateLater
        }
        clearChallengeQueue(reason: "app quit")
        if !hasGamesInPlay {
            // Reply once the queued journal and protocol-log writes (the
            // "app quit" line among them) have reached their files.
            quitReplyPending = true
            stopRuntime(reason: "app quit")
            completeQuitIfPending(quit: true)
            return .terminateLater
        }
        quitReplyPending = true
        finishing = .quit
        // The "Finishing games" sheet lives in the bot window: bring it up,
        // or quitting would seem to do nothing.
        services.openBotWindow(self)
        let manager = runtime.manager
        Task {
            await drain()
            await withdrawPendingChallengesAfterDrain(manager: manager)
        }
        return .terminateLater
    }

    private func completeQuitIfPending(quit: Bool) {
        guard quitReplyPending else { return }
        quitReplyPending = false
        guard quit else {
            services.replyToTerminate(false)
            return
        }
        // Let journal and protocol-log writes already queued reach the files
        // before the process exits; anything later is refused and logged
        // rather than racing the exit.
        let replyToTerminate = services.replyToTerminate
        Task { @MainActor in
            await shutdown(reason: "app quit")
            replyToTerminate(true)
        }
    }

    // MARK: - Shutdown

    /// The shutdown under way or done; every caller awaits the same one.
    private var shutdownTask: Task<Void, Never>?

    /// The controller has shut down (or is shutting down) and does no more
    /// file work.
    var isShutDown: Bool {
        shutdownTask != nil
    }

    /// Stop the bot for good and wait until nothing more reaches its data
    /// folder: stop the runtime if one is up, cancel the controller's own
    /// timers, then close the journal queue and the general file queue.
    /// Closing a queue first runs everything already enqueued on it — the
    /// stopped runtime's lock release and any journal lines already queued,
    /// every protocol event recorded so far, including this shutdown's own —
    /// and then refuses all later work, writing each refusal to the session
    /// log.
    ///
    /// Work started before the shutdown may still finish after it: a request
    /// in flight (an opponent-profile fetch, a challenge withdrawal the
    /// teardown started) still completes, and its gate events and request
    /// record are protocol-log appends. Those are refused, so once this
    /// returns the folder can be deleted without an append recreating
    /// `Protocol/` in the middle of the removal (which makes the removal
    /// fail). Abandoned game sessions wind down the same way: a journal line
    /// they produce after the close is refused. The request gate is left
    /// open on purpose: closing it would also stop the withdrawals of our
    /// unanswered challenges, and a challenge left standing can be accepted
    /// into a game nobody plays.
    ///
    /// The app calls this when it quits; tests call it before deleting a
    /// controller's temporary data folder. A controller that has shut down
    /// does not go online again. Idempotent: a second call waits for the
    /// first to finish.
    func shutdown(reason: String) async {
        if let shutdownTask {
            await shutdownTask.value
            return
        }
        let task = Task { @MainActor in
            await performShutdown(reason: reason)
        }
        shutdownTask = task
        await task.value
    }

    private func performShutdown(reason: String) async {
        protocolLog.record(.lifecycle, "shutting down: \(reason)")
        // First, so an index change during the rest of the shutdown
        // schedules no computation (synchronous: nothing is awaited before
        // the runtime stops).
        recordStatistics.stopScheduling()
        stopRuntime(reason: reason)
        await awaitOutstandingChallengeTraffic()
        cancelAutoFollowHold()
        gridClockTask?.cancel()
        gridClockTask = nil
        // The journal queue first: a stopped runtime's lock release and any
        // journal lines it already queued are on it.
        await journalQueue.close(reason: "the bot shut down: \(reason)")
        await fileQueue.close(reason: "the bot shut down: \(reason)")
        // After the close, so every append queued before it is counted.
        challengeLogRecorder.logSummary()
        await recordStatistics.shutdown(reason: reason)
        SessionLogger.shared.log("[LICHESS-BOT] shut down: \(reason)")
    }

    /// Wait, within `challengeWithdrawalShutdownLimit`, for challenge sends
    /// still in flight and then for the withdrawals of our unanswered
    /// challenges, so they reach Lichess (and the protocol log) before the
    /// queues close and the process exits. A send in flight when the runtime
    /// stopped withdraws what it created, so sends are waited for first. A
    /// withdrawal still unanswered at the limit is cancelled and logged:
    /// that challenge may still stand.
    private func awaitOutstandingChallengeTraffic() async {
        let deadline = ContinuousClock.now + challengeWithdrawalShutdownLimit
        while challengeSendsInFlight > 0, ContinuousClock.now < deadline {
            do {
                try await Task.sleep(for: Self.outstandingChallengeTrafficPollInterval)
            } catch is CancellationError {
                protocolLog.record(.anomaly, "shutdown stopped waiting for \(challengeSendsInFlight) challenge send(s): the wait was cancelled")
                return
            } catch {
                protocolLog.record(.anomaly, "shutdown stopped waiting for challenge sends: \(Self.safeDescription(error))")
                return
            }
        }
        if challengeSendsInFlight > 0 {
            protocolLog.record(.anomaly, "\(challengeSendsInFlight) challenge send(s) still in flight at shutdown; a challenge one creates may stand")
        }
        let withdrawals = challengeWithdrawals.values.map(\.task)
        guard !withdrawals.isEmpty else { return }
        let remaining = deadline - ContinuousClock.now
        let log = protocolLog
        let deadlineTask = Task {
            do {
                try await Task.sleep(for: max(remaining, .zero))
            } catch is CancellationError {
                // Every withdrawal finished first.
                return
            } catch {
                log.record(.anomaly, "the shutdown's withdrawal deadline failed: \(LichessBotRedaction.redact(error.localizedDescription))")
            }
            for withdrawal in withdrawals {
                withdrawal.cancel()
            }
        }
        for withdrawal in withdrawals {
            await withdrawal.value
        }
        deadlineTask.cancel()
    }

    // MARK: - Challenges (plan §7.1)

    /// Fetch the online-bots list, or join the fetch already under way;
    /// returns when that fetch has finished, whether or not it succeeded
    /// (a failure raises an alarm and leaves the previous list).
    func refreshOnlineBots() async {
        await onlineBotsRefreshTask().value
    }

    /// The online-bots fetch under way, started now if none is. Never a
    /// second fetch while one is in flight.
    ///
    /// A fetch still in flight when the controller shuts down is left to
    /// finish, like an opponent-profile fetch: its request record (and any
    /// failure alarm's log line) reaches only closed queues, which refuse
    /// it. Cancelling it instead would only turn it into a failure alarm.
    @discardableResult
    private func onlineBotsRefreshTask() -> Task<Void, Never> {
        if let onlineBotsRefresh {
            return onlineBotsRefresh
        }
        let task = Task {
            await fetchOnlineBots()
            // Stored below before this body can run (both are on the main
            // actor, and nothing between them suspends), and nothing else
            // replaces it while it runs, so this clears this fetch's own entry.
            onlineBotsRefresh = nil
        }
        onlineBotsRefresh = task
        return task
    }

    private func fetchOnlineBots() async {
        onlineBotsRequestedAt = Date()
        do {
            let client = try await accountClient()
            onlineBots = try await client.onlineBots(count: LichessBotLimits.onlineBotsMaximum)
            onlineBotsFetchedAt = Date()
        } catch {
            raiseAlarm("Loading online bots failed: \(Self.safeDescription(error))")
        }
    }

    // MARK: - Player notes (plan §7.2)

    /// Load favorites and bot limit times from disk. A missing file is an
    /// empty set of notes; an unreadable one raises an alarm and leaves the
    /// notes unloaded (so nothing overwrites the file).
    ///
    /// Loaded once: from then on the notes in memory are the truth and each
    /// change saves them, so reading the file again (the bot window
    /// reopening, or its load overlapping going online's) could replace a
    /// change whose save hasn't landed. Unloaded notes are tried again on
    /// the next call.
    func loadPlayerNotes() async {
        guard playerNotes == nil else { return }
        let url = dataDirectory.playerNotesURL
        do {
            var notes = try await fileQueue.run {
                try LichessBotPlayerNotes.load(from: url)
            }
            // Another load finished first; its notes may have changed since.
            guard playerNotes == nil else { return }
            let now = Date()
            notes.pruneExpiredLimits(now: now)
            let limitsInFile = notes.botLimitUntil
            // A refusal recorded while the notes weren't loaded was kept only
            // in `botLimitUntil`. Merge both ways, the later end winning, so
            // from here the notes and the live limits hold the same limits —
            // the Favorites tab reads the notes — and save the notes when
            // that added a limit, or it would be lost at the next launch.
            notes.botLimitUntil.merge(botLimitUntil) { max($0, $1) }
            notes.pruneExpiredLimits(now: now)
            botLimitUntil = notes.botLimitUntil
            playerNotes = notes
            if notes.botLimitUntil != limitsInFile {
                savePlayerNotes(notes)
            }
        } catch {
            raiseAlarm("Loading favorites failed (\(url.lastPathComponent)): \(error.localizedDescription)")
        }
    }

    // MARK: - Challenge log (challenge-log plan §3.4)

    /// The challenge log's ledger: every challenge, in both directions, and
    /// where it ended up. Nil until loaded.
    var challengeLedger: LichessBotChallengeLedger? {
        challengeLogRecorder.ledger
    }

    /// Load the challenge log's ledger, once (the bot window opening, going
    /// online). Losing it never stops the bot: a failed load is an alarm,
    /// and recording goes on.
    func loadChallengeLog() async {
        let wasLoaded = challengeLedger != nil
        await challengeLogRecorder.load()
        guard !wasLoaded, challengeLedger != nil, challengeHistory == nil else { return }
        // Off the caller's path: going online doesn't wait for the rebuild.
        Task {
            await rebuildChallengeHistory()
        }
    }

    // MARK: - Challenge history (challenge-log plan §3.7)

    /// Bring `Challenges/reconstructed-from-protocol.json` up to date and
    /// read it (the bot window's Rebuild button, and once after the
    /// challenge log loads). It runs on the general file queue; it is
    /// skipped while another rebuild runs, before the challenge log has
    /// loaded (its first entry is the cutoff), and with no account
    /// configured (directions depend on it). Written only when its bytes
    /// change; idempotent.
    func rebuildChallengeHistory() async {
        guard challengeHistoryStatus != .rebuilding else { return }
        guard challengeLedger != nil else { return }
        let ourAccountID = accountID
        guard !ourAccountID.isEmpty else {
            challengeHistoryStatus = .noAccount
            return
        }
        challengeHistoryStatus = .rebuilding
        if index == nil {
            await refreshIndex()
        }
        let directory = dataDirectory
        let cutoff = challengeLogRecorder.liveLogFirstEntryAt
        do {
            let result = try await fileQueue.run {
                try directory.createDirectories()
                return try LichessBotChallengeReconstructionStore.update(in: directory, ourAccountID: ourAccountID, liveLogFirstEntryAt: cutoff)
            }
            if let reason = result.undecodableStoredFile {
                SessionLogger.shared.log("[LICHESS-BOT] \(directory.reconstructedChallengesURL.lastPathComponent) didn't decode (\(reason)); rebuilt")
            }
            let lookup = LichessBotReconstructedChallengeLookup(result.reconstruction)
            challengeHistoryLookup = lookup
            challengeHistory = result.reconstruction
            challengeHistoryStatus = .ready(result.outcome, at: Date())
            refreshChallengeOutcomeLog()
            if let rows = index?.rows {
                SessionLogger.shared.log(LichessBotChallengeReconstructionStore.summaryLine(result, games: lookup.gameCounts(gameIDs: rows.map(\.gameID))))
            } else {
                SessionLogger.shared.log("[LICHESS-BOT] challenge history reconstructed: rows=\(result.reconstruction.rows.count) (games not counted: the games index isn't loaded); \(result.outcome.rawValue)")
            }
            refreshGameOrigins()
        } catch {
            challengeHistoryStatus = .failed(Self.safeDescription(error))
            raiseAlarm("Rebuilding the challenge history from the protocol log failed: \(Self.safeDescription(error))")
        }
    }

    /// Recompute `originsByGameID` for every indexed game, and log each
    /// game whose record and challenge log disagree (once per game): the
    /// record wins, and the disagreement is never hidden.
    private func refreshGameOrigins() {
        publishGameOrigins(resolvedGameOrigins())
    }

    /// Assigned only on a change: every assignment redraws the views that
    /// read it and reports to the statistics.
    private func publishGameOrigins(_ origins: [String: LichessBotGameOriginDisplay]) {
        if origins != originsByGameID {
            originsByGameID = origins
        }
    }

    /// Every indexed game's origin, resolved from the record, the challenge
    /// log and the rebuilt history; logs each disagreement once per game.
    private func resolvedGameOrigins() -> [String: LichessBotGameOriginDisplay] {
        gameOriginRefreshCount += 1
        let ledger = challengeLedger
        let cutoff = challengeLogRecorder.liveLogFirstEntryAt
        originsResolvedWithCutoff = cutoff
        guard let rows = index?.rows else {
            return [:]
        }
        var origins: [String: LichessBotGameOriginDisplay] = [:]
        origins.reserveCapacity(rows.count)
        for row in rows {
            origins[row.gameID] = LichessBotGameOriginDisplay.resolve(
                gameID: row.gameID, createdAt: row.createdAt, recorded: row.origin,
                ledger: ledger, reconstruction: challengeHistoryLookup, liveLogFirstEntryAt: cutoff)
            if let recorded = row.origin, recorded.isDetermined,
               let ledgerRow = ledger?.row(challengeID: row.gameID),
               let fromLog = LichessBotGameOrigin.fromChallengeLog(gameID: row.gameID, row: ledgerRow),
               fromLog != recorded,
               loggedOriginDisagreements.insert(row.gameID).inserted {
                SessionLogger.shared.log("[LICHESS-BOT] origin disagreement for \(row.gameID): record \(recorded.token), challenge log \(fromLog.token); showing the record's")
            }
        }
        return origins
    }

    /// A challenge fact was recorded: re-resolve the origins only when it
    /// can change one — it names an indexed game (a game's id is its
    /// challenge's), or it started the live log, which moves the cutoff
    /// every origin is resolved against. Resolving every game on every fact
    /// is main-actor work that grows with the whole history.
    private func refreshGameOrigins(after event: LichessBotChallengeLogEvent) {
        let namesIndexedGame: Bool
        if case .challenge(let id)? = LichessBotChallengeLedgerRowKey(event) {
            namesIndexedGame = indexedGameIDs.contains(id)
        } else {
            namesIndexedGame = false
        }
        guard namesIndexedGame || challengeLogRecorder.liveLogFirstEntryAt != originsResolvedWithCutoff else { return }
        refreshGameOrigins()
    }

    /// The one funnel for challenge facts: the ledger and the log's files
    /// change only here (through the recorder), in one synchronous step.
    private func recordChallengeEvent(_ event: LichessBotChallengeLogEvent) {
        challengeLogRecorder.record(event)
    }

    // MARK: - Game-start alerts (owner request 2026-10-13)

    /// Hand a game's origin to the alert tracker; play the alert if this
    /// decides one.
    private func noteGameStartAlertOrigin(_ origin: LichessBotGameOrigin, gameID: String) {
        if let alert = gameStartAlertTracker.originKnown(origin, gameID: gameID) {
            playGameStartAlert(alert, gameID: gameID)
        }
    }

    /// Hand a game's opponent kind to the alert tracker once the listed game
    /// knows it (from `gameFull`), by the live game's own rule
    /// (`LichessBotOpponentKind.of`); play the alert if this decides one.
    /// Cheap when the game isn't waiting, so it runs after every game event.
    private func noteGameStartAlertOpponent(gameID: String) {
        guard gameStartAlertTracker.isWaiting(gameID), let kind = listedGame(gameID)?.opponent?.kind else { return }
        if let alert = gameStartAlertTracker.opponentKnown(kind, gameID: gameID) {
            playGameStartAlert(alert, gameID: gameID)
        }
    }

    /// Play a game-start alert with the sound and repeat count in force now,
    /// so a changed setting applies to the next game. None chosen plays
    /// nothing.
    private func playGameStartAlert(_ alert: LichessBotGameStartAlert, gameID: String) {
        let setting = alert.sound(in: settings.alerts)
        guard let soundName = setting.soundName else { return }
        let times = setting.repeatCount
        SessionLogger.shared.log("[LICHESS-BOT] game \(gameID): \(alert.logDescription); playing sound \(soundName) ×\(times)")
        do {
            try gameStartAlertPlayer.enqueue(soundName: soundName, times: times) { [weak self] error in
                self?.protocolLog.record(.anomaly, "game-start alert sound failed: \(error.localizedDescription)", gameID: gameID)
                SessionLogger.shared.log("[LICHESS-BOT] game \(gameID): game-start alert sound \(soundName) failed: \(error.localizedDescription)")
            }
        } catch {
            protocolLog.record(.anomaly, "game-start alert sound failed: \(error.localizedDescription)", gameID: gameID)
            SessionLogger.shared.log("[LICHESS-BOT] game \(gameID): game-start alert sound \(soundName) failed: \(error.localizedDescription)")
        }
    }

    // MARK: - Game origin (challenge-log plan §3.5)

    /// A challenge fact was recorded: a game waiting for its origin may now
    /// be decided.
    private func challengeFactRecorded(_ event: LichessBotChallengeLogEvent) {
        guard case .challenge(let id)? = LichessBotChallengeLedgerRowKey(event),
              let origin = gameOriginResolver.challengeKnown(gameID: id, ledger: challengeLedger) else { return }
        writeGameOrigin(origin, gameID: id)
    }

    /// The ledger loaded: decide every game that waited for it.
    private func decideWaitingGameOrigins() {
        for gameID in gameOriginResolver.waitingGameIDs.sorted() {
            if let origin = gameOriginResolver.challengeKnown(gameID: gameID, ledger: challengeLedger) {
                writeGameOrigin(origin, gameID: gameID)
            }
        }
    }

    /// Show, log and journal a game's origin. The journal write goes through
    /// the runtime's journal writer; with no runtime (the bot went offline)
    /// it is not written, and the game's origin shows through the challenge
    /// log instead.
    private func writeGameOrigin(_ origin: LichessBotGameOrigin, gameID: String) {
        listedGame(gameID)?.setOrigin(origin)
        noteGameStartAlertOrigin(origin, gameID: gameID)
        var fields = ["origin": origin.token]
        if let challengeID = origin.challengeID {
            fields["challenge"] = challengeID
        }
        protocolLog.record(.game, "game origin: \(origin.token)", gameID: gameID, fields: fields)
        SessionLogger.shared.log("[LICHESS-BOT] game \(gameID) origin: \(origin.token) (\(String(describing: origin)))")
        guard let journal = runtime?.journal else {
            SessionLogger.shared.log("[LICHESS-BOT] game \(gameID): origin \(origin.token) not written to the journal: the bot is offline")
            return
        }
        Task {
            await journal.recordOrigin(origin, gameID: gameID)
        }
    }

    // MARK: - Challenge outcomes

    /// Load the outcome log: since P6 a fold of the challenge log, so this
    /// loads the challenge log (once) and folds it. The old
    /// `challenge-outcomes.json` stays on disk as it was.
    func loadChallengeOutcomes() async {
        await loadChallengeLog()
        refreshChallengeOutcomeLog()
    }

    /// Refold the outgoing and incoming outcome logs from the challenge log
    /// and the rebuilt history. Assigned only on a change: every assignment redraws the
    /// Overview.
    private func refreshChallengeOutcomeLog() {
        guard let ledger = challengeLedger else { return }
        let folded = LichessBotChallengeOutcomeLog.fold(
            ledger: ledger, history: challengeHistory,
            liveLogFirstEntryAt: challengeLogRecorder.liveLogFirstEntryAt, now: Date())
        if folded != challengeOutcomeLog {
            challengeOutcomeLog = folded
        }
        let incoming = LichessBotIncomingChallengeOutcomeLog.fold(
            ledger: ledger, history: challengeHistory,
            liveLogFirstEntryAt: challengeLogRecorder.liveLogFirstEntryAt, now: Date())
        if incoming != incomingChallengeOutcomeLog {
            incomingChallengeOutcomeLog = incoming
        }
    }

    /// Write an outcome to the protocol log with the rolling credit counts,
    /// after the fact it describes is in the challenge log.
    private func logChallengeOutcome(_ what: String) {
        refreshChallengeOutcomeLog()
        let summary = challengeOutcomeLog?.summary(now: Date())
        protocolLog.record(.challenge, "challenge outcome: \(what)", fields: [
            "credits_day": summary.map { "\($0.creditsLastDay)/\(LichessBotChallengeCredits.perDay)" } ?? "not loaded",
            "credits_minute": summary.map { "\($0.creditsLastMinute)/\(LichessBotChallengeCredits.perMinute)" } ?? "not loaded",
        ])
    }

    /// Log a created challenge's answer (the challenge log already holds
    /// the fact; the outcome log is its fold).
    private func resolveChallengeOutcome(challengeID: String, _ outcome: LichessBotChallengeOutcome) {
        logChallengeOutcome("\(challengeID) \(Self.describe(outcome))")
        updateFillingOpenSlotsProgress { progress in
            progress.noteAnswered(challengeID: challengeID, accepted: outcome == .accepted)
        }
    }

    nonisolated static func describe(_ outcome: LichessBotChallengeOutcome) -> String {
        switch outcome {
        case .accepted:
            return "accepted"
        case .declined(let reason):
            return "declined (\(reason.keyText))"
        case .canceled:
            return "canceled"
        case .offline:
            return "offline"
        case .refused(let refusal):
            return "refused: \(refusal.kind.label), HTTP \(refusal.httpStatus)\(refusal.text.map { ": \($0)" } ?? "")"
        }
    }

    /// Who `username` is for credit costs, from their title.
    nonisolated static func challengeOpponentKind(title: String?) -> LichessBotChallengeOpponentKind {
        title == "BOT" ? .bot : .human
    }

    func toggleFavorite(_ userID: String) {
        guard var notes = playerNotes else {
            raiseAlarm("Favorites aren't loaded; not changing them")
            return
        }
        notes.toggleFavorite(userID)
        playerNotes = notes
        savePlayerNotes(notes)
    }

    /// Each bot's bot-vs-bot daily limit end, from Lichess's own refusals,
    /// by lowercased id: what the running bot consults (matchmaking, the
    /// challenge queue, the Challenge sheet). Loaded from the player notes,
    /// where refusals are also saved, but kept here even when the notes
    /// couldn't be loaded, so a refused bot is never asked again too early.
    /// Once the notes load they hold the same limits as this map: loading
    /// merges both ways and saves what the notes gained.
    private(set) var botLimitUntil: [String: Date] = [:]

    /// When `userID`'s bot-vs-bot limit ends, if that is still ahead of `now`.
    func botLimitEnds(_ userID: String, now: Date) -> Date? {
        guard let until = botLimitUntil[userID.lowercased()], until > now else { return nil }
        return until
    }

    /// The player notes as the bot lists and matchmaking read them: with the
    /// live bot limits. Unloaded notes (an unreadable file) are known to
    /// hold no favorites or cool-downs — what an absent notes value told
    /// those readers before — while the limits still count.
    var playerNotesWithLiveBotLimits: LichessBotPlayerNotes {
        var notes: LichessBotPlayerNotes
        if let playerNotes {
            notes = playerNotes
        } else {
            notes = LichessBotPlayerNotes()
        }
        notes.botLimitUntil = botLimitUntil
        return notes
    }

    /// When DCM's own daily bot-game limit ends, if Lichess reported one
    /// still in force at `now`. Kept in `botLimitUntil` under DCM's own id —
    /// DCM is a bot like the others there — so the player notes persist it
    /// across a relaunch and there is one record of it. Every bot game DCM
    /// would send reads it here (`LichessBotBotGameBudget.block`); incoming
    /// challenges don't, since Lichess answers each acceptance itself. It is
    /// the only thing that stops DCM's bot challenges: DCM's own count never
    /// does.
    func ownBotGameLimitEnds(now: Date) -> Date? {
        botLimitEnds(accountID, now: now)
    }

    /// The Overview's line while bot games are paused by Lichess; nil when
    /// they aren't.
    func ownBotGameLimitText(now: Date) -> String? {
        ownBotGameLimitEnds(now: now).map { LichessBotOwnBotGameLimit.pausedText(until: $0, now: now) }
    }

    /// Lichess refused a request because DCM is at its own daily bot-game
    /// limit (the gate's `.ownBotGameLimitRefused`, the one path that
    /// records it). Lichess's time replaces whatever was recorded before,
    /// earlier or later: it is the authority. Logged once per new end time, so
    /// a later refusal (an incoming challenge accepted in a race) repeating
    /// the same end adds nothing.
    private func recordOwnBotGameLimit(_ refusal: LichessBotOwnBotGameLimitRefusal, label: String) {
        let limit = LichessBotOwnBotGameLimit(refusal)
        let ownID = accountID
        let previous = botLimitUntil[ownID]
        // Lichess reports whole seconds, so the same limit read twice can
        // differ by a second; only a different end is news.
        let unchanged = previous.map { abs($0.timeIntervalSince(limit.until)) <= LichessBotOwnBotGameLimit.roundingMargin } ?? false
        botLimitUntil[ownID] = limit.until
        if !unchanged {
            let today = botGamesTodayText(at: refusal.respondedAt)
            let endText = limit.until.formatted(date: .abbreviated, time: .standard)
            let source: String
            switch limit.endSource {
            case .lichess:
                source = "Lichess's time"
            case .recheck:
                source = "Lichess gave no time; asking again then"
            }
            let line = "DCM is at Lichess' daily bot-game limit (on \(label)): bot games paused until \(endText) (\(source)); human games unaffected; DCM's own count: \(today)"
            protocolLog.record(.challenge, line, fields: ["until": ISO8601DateFormatter().string(from: limit.until), "source": "\(limit.endSource)"])
            SessionLogger.shared.log("[LICHESS-BOT] \(line)")
        }
        guard var notes = playerNotes else {
            protocolLog.record(.anomaly, "player notes aren't loaded: DCM's own bot-game limit is kept in memory, and saved with the notes if they load later this launch")
            return
        }
        notes.botLimitUntil[ownID] = limit.until
        playerNotes = notes
        savePlayerNotes(notes)
    }

    /// DCM's own count of today's bot games at `instant`, for the log line
    /// that records Lichess's refusal (the same count the Challenge sheet
    /// shows).
    private func botGamesTodayText(at instant: Date) -> String {
        switch accountGameCounts(now: instant, calendar: .current) {
        case .loading: return "game records not loaded"
        case .failed(let message): return "unavailable (\(message))"
        case .counted(let counts): return "\(counts.botGamesToday) bot games today"
        }
    }

    private func recordBotLimit(_ refusal: LichessBotBotLimitRefusal.Parsed) {
        protocolLog.record(.challenge, "\(refusal.userID) is at its bot-game limit (\(refusal.gamesPlayed)) until \(refusal.until.formatted(date: .abbreviated, time: .standard))")
        botLimitUntil[refusal.userID] = refusal.until
        guard var notes = playerNotes else {
            protocolLog.record(.anomaly, "player notes aren't loaded: \(refusal.userID)'s bot-game limit is kept in memory, and saved with the notes if they load later this launch")
            return
        }
        notes.botLimitUntil[refusal.userID] = refusal.until
        playerNotes = notes
        savePlayerNotes(notes)
    }

    private func savePlayerNotes(_ notes: LichessBotPlayerNotes) {
        let url = dataDirectory.playerNotesURL
        let queue = fileQueue
        Task {
            do {
                try await queue.run {
                    try notes.save(to: url)
                }
            } catch {
                raiseAlarm("Saving favorites failed (\(url.lastPathComponent)): \(error.localizedDescription)")
            }
        }
    }

    /// Online and playing flags for every favorite (the Favorites tab shows
    /// both, and the online list reports neither for players missing from
    /// it), at housekeeping priority.
    func refreshFavoriteStatuses() async {
        guard let notes = playerNotes else { return }
        do {
            try await refreshPlayerStatuses(notes.favoriteIDs)
        } catch {
            raiseAlarm("Checking favorites' online status failed: \(Self.safeDescription(error))")
        }
    }

    /// Fetch statuses for those of `ids` not asked for within
    /// `playerStatusMaximumAge`, in batches at housekeeping priority. An id
    /// Lichess leaves out loses any older status, so a closed account
    /// doesn't keep showing online.
    func refreshPlayerStatuses(_ ids: [String]) async throws {
        let now = Date()
        let stale = Set(ids.map { $0.lowercased() }).filter { id in
            guard let fetchedAt = playerStatusFetchedAt[id] else { return true }
            return now.timeIntervalSince(fetchedAt) >= Self.playerStatusMaximumAge
        }
        guard !stale.isEmpty else { return }
        let fetched = try await userStatuses(Array(stale))
        let fetchedAt = Date()
        for id in stale {
            playerStatuses[id] = fetched[id]
            playerStatusFetchedAt[id] = fetchedAt
        }
    }

    // MARK: - Opponent profiles (plan §14.3b)

    /// Start fetching an opponent's profile and Lichess head-to-head, once
    /// per app session, in the background at housekeeping priority (the gate
    /// never starts it while a move is due). `retry` refetches after a
    /// failure; nothing retries on its own.
    func loadOpponentProfile(_ username: String, retry: Bool = false) {
        let id = username.lowercased()
        guard id != accountID else { return }
        if let existing = opponentProfiles[id] {
            guard retry, case .failed = existing else { return }
        }
        opponentProfiles[id] = .loading
        Task {
            await fetchOpponentProfile(username: username, id: id)
        }
    }

    private func fetchOpponentProfile(username: String, id: String) async {
        do {
            let client = try await accountClient()
            let user = try await client.user(username: username)
            var crosstable: LichessBotCrosstable?
            var crosstableError: String?
            do {
                crosstable = try await client.crosstable(accountID, id)
            } catch {
                crosstableError = Self.safeDescription(error)
            }
            opponentProfiles[id] = .loaded(user, crosstable: crosstable, crosstableError: crosstableError)
        } catch {
            opponentProfiles[id] = .failed(Self.safeDescription(error))
        }
    }

    /// Every game's start (`LichessBotGameStart`): `filedRows`, then live
    /// games not filed yet. The one merge of the two that the account
    /// grid's counts (today's bot games among them) and matchmaking's
    /// contact memory read.
    private func gameStarts(filedRows: [LichessBotGameSummary]) -> [LichessBotGameStart] {
        LichessBotGameStart.all(filedRows: filedRows, liveGames: games)
    }

    /// The account grid's per-speed counts at `now`
    /// (`LichessBotAccountGameCounts`): loading until the games index has
    /// loaded, live games included.
    func accountGameCounts(now: Date, calendar: Calendar) -> LichessBotAccountGameCounts.Reading {
        guard let rows = index?.rows else { return .loading }
        do {
            return .counted(try LichessBotAccountGameCounts(filedRows: rows, gameStarts: gameStarts(filedRows: rows), now: now, calendar: calendar))
        } catch {
            return .failed(Self.safeDescription(error))
        }
    }

    /// A speed's leaderboard, fetched when asked for and kept for
    /// `leaderboardMaximumAge` (Lichess itself recomputes it every few
    /// minutes).
    private(set) var leaderboards: [LichessBotSpeed: (fetchedAt: Date, users: [LichessBotLeaderboardUser])] = [:]
    private static let leaderboardMaximumAge: TimeInterval = 300

    func refreshLeaderboard(_ speed: LichessBotSpeed, force: Bool = false) async throws {
        if !force, let cached = leaderboards[speed], Date().timeIntervalSince(cached.fetchedAt) < Self.leaderboardMaximumAge {
            return
        }
        let client = try await accountClient()
        leaderboards[speed] = (Date(), try await client.leaderboard(speed: speed, count: LichessBotLimits.leaderboardMaximum))
    }

    /// The highest-rated online humans from Lichess's undocumented
    /// `/player/online`, refetched only after `onlinePlayersMaximumAge`
    /// (matching how often Lichess refreshes it).
    private(set) var onlinePlayers: (fetchedAt: Date, users: [LichessBotUserSummary])?
    private static let onlinePlayersMaximumAge: TimeInterval = 120

    func refreshOnlinePlayers() async throws {
        if let onlinePlayers, Date().timeIntervalSince(onlinePlayers.fetchedAt) < Self.onlinePlayersMaximumAge {
            return
        }
        let client = try await accountClient()
        onlinePlayers = (Date(), try await client.onlinePlayers())
    }

    /// Online and playing flags for players, by lowercased id, in batches of
    /// at most `LichessBotLimits.userStatusMaximumIDs` (housekeeping
    /// priority; Lichess calls this endpoint cheap).
    func userStatuses(_ ids: [String]) async throws -> [String: LichessBotUserStatus] {
        let client = try await accountClient()
        var statuses: [String: LichessBotUserStatus] = [:]
        var start = 0
        while start < ids.count {
            let batch = Array(ids[start..<min(start + LichessBotLimits.userStatusMaximumIDs, ids.count)])
            for status in try await client.usersStatus(ids: batch) {
                statuses[status.id.lowercased()] = status
            }
            start += LichessBotLimits.userStatusMaximumIDs
        }
        return statuses
    }

    /// Read the pending challenges' players' statuses when
    /// `LichessBotPendingOpponentStatuses.needsRead` says so; one read at a
    /// time, never blocking the poll loop. A failed read is shown on the rows
    /// and retried after the same interval; it raises no alarm, since the
    /// rows are only informational.
    private func refreshPendingOpponentStatusesIfDue() {
        guard pendingOpponentStatusRefresh == nil, runtime != nil else { return }
        let ids = Set(pendingChallenges.map { $0.username.lowercased() })
        let now = Date()
        guard pendingOpponentStatuses.needsRead(of: ids, now: now) else { return }
        pendingOpponentStatuses.noteReadStarted(at: now)
        pendingOpponentStatuses.noteReadRequested(ids)
        let generationAtStart = runtimeGeneration
        pendingOpponentStatusRefresh = Task {
            let result: Result<[String: LichessBotUserStatus], Error>
            do {
                result = .success(try await userStatuses(ids.sorted()))
            } catch {
                result = .failure(error)
            }
            // Teardown reset the statuses and the task for the next runtime.
            guard runtimeGeneration == generationAtStart else { return }
            pendingOpponentStatusRefresh = nil
            switch result {
            case .success(let statuses):
                pendingOpponentStatuses.noteRead(statuses, at: Date())
            case .failure(let error):
                pendingOpponentStatuses.noteReadFailed(Self.safeDescription(error))
                protocolLog.record(.anomaly, "pending opponents' status read failed: \(Self.safeDescription(error))")
            }
        }
    }

    func autocompleteUsers(_ term: String) async throws -> [LichessBotLightUser] {
        let client = try await accountClient()
        return try await client.autocompleteUsers(term: term)
    }

    /// Opponents from DCM's own records, most recent game first, one row
    /// each (the Username tab before anything is typed). Nil until the
    /// games index loads.
    var recentOpponents: [LichessBotLightUser]? {
        guard let rows = index?.rows else { return nil }
        var seen: Set<String> = []
        var result: [LichessBotLightUser] = []
        for row in rows.sorted(by: { $0.createdAt > $1.createdAt }) {
            guard let id = row.opponentID, let name = row.opponentName, seen.insert(id).inserted else { continue }
            result.append(LichessBotLightUser(id: id, name: name, title: row.opponentTitle, online: nil))
        }
        return result
    }

    func lookUpUser(_ username: String) async throws -> LichessBotUserSummary {
        let client = try await accountClient()
        do {
            return try await client.user(username: username)
        } catch LichessBotAPIError.http(404, _) {
            // Lichess answers an unknown username with its HTML "not found"
            // page; say what it means instead.
            throw LichessBotControllerError.noSuchPlayer(username)
        }
    }

    /// Send the operator's challenge. The bot must be online (the game
    /// arrives on its event stream). Several may be pending, within the
    /// concurrent-game limit and the per-opponent limit.
    func sendChallenge(to username: String, request: LichessBotOutgoingChallenge) async throws {
        try await sendChallenge(to: username, request: request, origin: .manual)
    }

    /// Send a challenge on behalf of `origin`, which the pending challenge
    /// keeps so its decline is answered the way its sender calls for. Every
    /// send — the operator's, the queue's and matchmaking's — goes through
    /// here, so every check applies to all of them alike.
    private func sendChallenge(to username: String, request: LichessBotOutgoingChallenge, origin: ChallengeOrigin) async throws {
        guard let runtime, connection == .online else {
            throw LichessBotControllerError.notOnline
        }
        let limit = settings.challenge.maxConcurrentGames
        let committed = committedGameSlots
        guard committed < limit else {
            throw LichessBotControllerError.concurrentGameLimit(limit: limit, committed: committed)
        }
        // Held for the POST, so a second send started meanwhile counts it.
        challengeSendsInFlight += 1
        defer { challengeSendsInFlight -= 1 }
        guard hasChallengeScope else {
            throw LichessBotControllerError.missingChallengeScope
        }
        let manager = runtime.manager
        let client = runtime.client
        let opponentID = username.lowercased()
        let perOpponentLimit = settings.challenge.maxSimultaneousGamesPerOpponent
        // Held in the manager for the POST, so an incoming challenge from the
        // same player, or a second send to them, counts this one.
        let reservation = await manager.reserveOutgoingChallenge(against: opponentID, perOpponentLimit: perOpponentLimit)
        guard reservation.reserved else {
            throw LichessBotControllerError.perOpponentGameLimit(username: username, limit: perOpponentLimit, committed: reservation.committedBefore)
        }
        let created: LichessBotChallenge
        let opponentKind: LichessBotChallengeOpponentKind
        do {
            guard self.runtime?.manager === manager else {
                throw LichessBotControllerError.notOnline
            }
            // Lichess keeps a challenge acceptable for hours after the
            // challenged player comes back, so a challenge to someone offline
            // could be accepted while DCM is gone. Only online players are
            // challenged.
            let statuses = try await client.usersStatus(ids: [username])
            guard let status = statuses.first(where: { $0.id.lowercased() == opponentID }) else {
                throw LichessBotControllerError.noSuchPlayer(username)
            }
            // Who was challenged, as known now: a refused send has no
            // challenge snapshot to name them in the Challenge Log.
            let sentTo = LichessBotChallengeParty(sentTo: status, summary: knownSummary(of: opponentID, origin: origin), speed: LichessBotSpeed.forClock(limitSeconds: request.clockLimitSeconds, incrementSeconds: request.clockIncrementSeconds))
            guard status.online == true else {
                let offlineKind = Self.challengeOpponentKind(title: status.title)
                recordChallengeEvent(.outgoingNotCreated(
                    attemptID: UUID(), opponentID: opponentID, sender: origin.sender, request: request,
                    opponentKind: offlineKind, reason: .opponentOffline, creditCost: 0, opponent: sentTo))
                logChallengeOutcome("\(opponentID) offline")
                throw LichessBotControllerError.opponentOffline(status.name)
            }
            // The status check was awaited, so the bot may have gone
            // offline meanwhile.
            guard self.runtime?.manager === manager else {
                throw LichessBotControllerError.notOnline
            }
            opponentKind = Self.challengeOpponentKind(title: status.title)
            // Only here is the opponent known to be a bot. Once Lichess has
            // said DCM is at its daily bot-game limit, nobody's challenge to
            // a bot goes out until the time it gave: Lichess would refuse it.
            // DCM's own count of bot games never stops one (owner decision
            // 2026-10-23, `LichessBotBotGameBudget`).
            let checkedAt = Date()
            if opponentKind == .bot, let block = LichessBotBotGameBudget.block(ownLimitUntil: ownBotGameLimitEnds(now: checkedAt), now: checkedAt) {
                throw LichessBotControllerError.botGameBudget(block)
            }
            do {
                created = try await client.challenge(username: username, request: request)
            } catch {
                // A bot at its bot-vs-bot daily limit is refused with the
                // exact time it frees up (plan §7.2); remember it for the list.
                if case LichessBotAPIError.http(_, let message?) = error, let refusal = LichessBotBotLimitRefusal.parse(message) {
                    recordBotLimit(refusal)
                }
                if let refusal = LichessBotChallengeRefusal.classify(postError: error) {
                    let outcome = LichessBotChallengeOutcome.refused(refusal)
                    let charged = LichessBotChallengeOutcomeLog.creditCost(notCreated: outcome, kind: opponentKind)
                    recordChallengeEvent(.outgoingNotCreated(
                        attemptID: UUID(), opponentID: opponentID, sender: origin.sender, request: request,
                        opponentKind: opponentKind, reason: .refused(refusal), creditCost: charged, opponent: sentTo))
                    logChallengeOutcome("\(opponentID) \(Self.describe(outcome)); counted \(charged) credits (worst case)")
                } else if Self.challengePostMayHaveReachedLichess(error) {
                    protocolLog.record(.anomaly, "challenge to \(opponentID) failed without an answer from Lichess; outcome not recorded: \(Self.safeDescription(error))")
                    // A challenge may exist after all; its echo, if one comes,
                    // is attributed to this send. Counted at the worst-case
                    // cost, since it may have been charged.
                    recordChallengeEvent(.outgoingNotCreated(
                        attemptID: UUID(), opponentID: opponentID, sender: origin.sender, request: request,
                        opponentKind: opponentKind, reason: .noAnswer(error: Self.safeDescription(error)),
                        creditCost: LichessBotChallengeCredits.cost(for: opponentKind), opponent: sentTo))
                } else {
                    protocolLog.record(.anomaly, "challenge to \(opponentID) failed without an answer from Lichess; outcome not recorded: \(Self.safeDescription(error))")
                }
                throw error
            }
            recordChallengeEvent(.outgoingCreated(
                challenge: LichessBotChallengeSnapshot(created), sender: origin.sender, request: request,
                opponentKind: opponentKind, creditCost: LichessBotChallengeCredits.cost(for: opponentKind)))
            logChallengeOutcome("\(opponentID) challenge \(created.id) created; counted \(LichessBotChallengeCredits.cost(for: opponentKind)) credits (worst case: Lichess charges nothing if they follow DCM)")
            guard self.runtime?.manager === manager, connection == .online else {
                // The bot went offline, or began going offline, while the
                // challenge was being sent: withdraw it, or an acceptance
                // would start an abandoned game.
                withdraw(challengeID: created.id, client: client, reason: .wentOfflineWhileSending)
                resolveChallengeOutcome(challengeID: created.id, .canceled)
                throw LichessBotControllerError.notOnline
            }
        } catch {
            await manager.releaseOutgoingChallengeReservation(against: opponentID)
            throw error
        }
        pendingChallenges.append(PendingChallenge(id: created.id, username: username, sentAt: Date(), request: request, origin: origin, opponentKind: opponentKind))
        if case .matchmaking(trigger: .fillOpenSlots, fillMode: _, opponent: _) = origin {
            // Only the running fill sends with this trigger, one pass at a
            // time, so the challenge is that fill's.
            updateFillingOpenSlotsProgress { progress in
                progress.noteSent(challengeID: created.id)
                return true
            }
        }
        casualResendOffer = nil
        loadOpponentProfile(username)
        lastChallengeOutcome = nil
        // Turns the reservation into a pending challenge; may resolve at
        // once, if the answer already arrived.
        await manager.noteSentChallenge(id: created.id, opponentID: opponentID)
        protocolLog.record(.challenge, "challenge sent to \(username)", fields: ["id": created.id, "rated": "\(request.rated)", "clock": "\(request.clockLimitSeconds)+\(request.clockIncrementSeconds)", "color": request.color.rawValue])
    }

    /// The player's public summary as DCM holds it now, for the rating
    /// recorded with a send: matchmaking's pick, else the online-bots list,
    /// else a loaded profile; nil when DCM has none (a human the operator
    /// typed in, before their profile loads).
    private func knownSummary(of opponentID: String, origin: ChallengeOrigin) -> LichessBotUserSummary? {
        if case .matchmaking(_, _, let picked) = origin, picked.id.lowercased() == opponentID {
            return picked
        }
        if let listed = onlineBots.first(where: { $0.id.lowercased() == opponentID }) {
            return listed
        }
        if case .loaded(let profile, _, _)? = opponentProfiles[opponentID] {
            return profile
        }
        return nil
    }

    /// A failed withdrawal's result for the challenge log: Lichess answering
    /// 400/404 means the challenge is already gone (expired or answered);
    /// anything else is a failure.
    nonisolated static func withdrawalResult(forFailure error: Error) -> LichessBotWithdrawalResult {
        if case LichessBotAPIError.http(let status, let message) = error, status == 400 || status == 404 {
            return .alreadyGone(message: message.map(LichessBotRedaction.redact))
        }
        return .failed(error: safeDescription(error))
    }

    /// Whether a challenge POST that failed without Lichess's refusal may
    /// still have created a challenge: anything but the gate refusing to
    /// send it, or a URL that could not be built. A transport failure, a
    /// cancellation in flight or an undecodable success may all have left a
    /// challenge on Lichess, so the challenge log records them as sends with
    /// no answer.
    nonisolated static func challengePostMayHaveReachedLichess(_ error: Error) -> Bool {
        if error is LichessBotGateError {
            return false
        }
        if case LichessBotAPIError.invalidURL = error {
            return false
        }
        return true
    }

    /// Send the declined rated challenge again as casual, as the player
    /// asked. A failure is reported in the outcome line and the offer stays.
    func resendAsCasual() async {
        guard let offer = casualResendOffer else { return }
        do {
            try await sendChallenge(to: offer.username, request: offer.request, origin: .casualResendOffer)
        } catch {
            lastChallengeOutcome = "\(offer.username): resending as casual failed: \(Self.safeDescription(error))"
        }
    }

    /// The operator's Cancel.
    func cancelChallenge(id: String) async {
        await cancelChallenge(id: id, reason: .operatorCancel)
    }

    /// Withdraw a pending challenge and wait for Lichess's answer. A cancel
    /// of an id that isn't pending does nothing and writes nothing.
    private func cancelChallenge(id: String, reason: LichessBotWithdrawalReason) async {
        guard let runtime, let pending = pendingChallenges.first(where: { $0.id == id }) else { return }
        recordChallengeEvent(.withdrawalRequested(challengeID: id, reason: reason))
        do {
            try await runtime.client.cancelChallenge(id: id)
            recordChallengeEvent(.withdrawalResult(challengeID: id, result: .confirmed))
            await runtime.manager.clearOutgoingChallenge(id: id)
            if pendingChallenges.contains(where: { $0.id == id }) {
                pendingChallenges.removeAll { $0.id == id }
                lastChallengeOutcome = "\(pending.username): canceled"
            }
            resolveChallengeOutcome(challengeID: id, .canceled)
            scheduleChallengeQueuePump()
        } catch LichessBotAPIError.http(let status, let message) where status == 400 || status == 404 {
            // Lichess no longer knows the challenge: it expired or was
            // answered. It is no longer pending.
            recordChallengeEvent(.withdrawalResult(challengeID: id, result: .alreadyGone(message: message.map(LichessBotRedaction.redact))))
            await runtime.manager.clearOutgoingChallenge(id: id)
            pendingChallenges.removeAll { $0.id == id }
            lastChallengeOutcome = "\(pending.username): no longer pending (\(message ?? "HTTP \(status)"))"
            resolveChallengeOutcome(challengeID: id, .canceled)
            scheduleChallengeQueuePump()
        } catch {
            recordChallengeEvent(.withdrawalResult(challengeID: id, result: .failed(error: Self.safeDescription(error))))
            raiseAlarm("Cancelling the challenge to \(pending.username) failed: \(Self.safeDescription(error))")
        }
    }

    /// Withdraw a challenge on Lichess without waiting; a failure is logged.
    /// The withdrawal is tracked until its request ends, so shutdown can
    /// wait for it. The challenge log gets the request now and Lichess's
    /// answer when it comes — which can be after the runtime, and its
    /// instance lock, are gone (the log's per-append lock covers that).
    private func withdraw(challengeID: String, client: LichessBotAPIClient, reason: LichessBotWithdrawalReason) {
        let log = protocolLog
        let token = UUID()
        recordChallengeEvent(.withdrawalRequested(challengeID: challengeID, reason: reason))
        let task = Task {
            do {
                try await client.cancelChallenge(id: challengeID)
                log.record(.challenge, "withdrew challenge \(challengeID) on going offline")
                self.recordChallengeEvent(.withdrawalResult(challengeID: challengeID, result: .confirmed))
            } catch is CancellationError {
                log.record(.anomaly, "withdrawal of challenge \(challengeID) abandoned: the bot shut down before Lichess answered; the challenge may still stand")
                self.recordChallengeEvent(.withdrawalResult(challengeID: challengeID, result: .abandonedAtShutdown))
            } catch {
                log.record(.anomaly, "withdrawing challenge \(challengeID) failed: \(Self.safeDescription(error))")
                self.recordChallengeEvent(.withdrawalResult(challengeID: challengeID, result: Self.withdrawalResult(forFailure: error)))
            }
            // Only this withdrawal's own entry: a later withdrawal of the
            // same id replaced it and removes itself.
            if self.challengeWithdrawals[challengeID]?.token == token {
                self.challengeWithdrawals[challengeID] = nil
            }
        }
        challengeWithdrawals[challengeID] = (token: token, task: task)
    }

    // MARK: - Slots

    /// Everything holding one of the concurrent-game slots: games in
    /// progress, accepted challenges whose game is still starting, our
    /// challenges waiting for an answer, and sends under way. The one count
    /// every send decision uses — a single send, the queue and matchmaking.
    var committedGameSlots: Int {
        activeGameIDs.union(acceptedAwaitingStartIDs).count + pendingChallenges.count + challengeSendsInFlight
    }

    /// Slots a send may still take under the concurrent-game limit.
    var freeChallengeSlots: Int {
        settings.challenge.maxConcurrentGames - committedGameSlots
    }

    /// Why no challenge may be sent now, from the controller's own state and
    /// the latest gate snapshot, or nil when one may.
    private var outgoingSendBlockedReason: String? {
        guard runtime != nil else { return "the bot is offline" }
        if let holds = newGameHoldSummary {
            return "new games held: \(holds)"
        }
        switch connection {
        case .online:
            break
        case .draining:
            return "draining"
        case .offline, .connecting, .error:
            return "the bot is not Online"
        }
        if !hasChallengeScope {
            return "the token lacks challenge:write"
        }
        return Self.gateBlockedReason(gateSnapshot?.phase)
    }

    /// Why the request gate keeps a challenge from going out, or nil when it
    /// is open. No snapshot yet means the runtime hasn't polled it; the
    /// gate's own queueing still applies.
    private static func gateBlockedReason(_ phase: LichessBotRequestGate.Snapshot.Phase?) -> String? {
        switch phase {
        case .none, .open:
            return nil
        case .coolingDown:
            return "Lichess rate limit: requests paused"
        case .closed(let reason):
            return "the request gate is closed (\(reason))"
        }
    }

    // MARK: - Challenge queue (plan §7.3 A)

    /// Why the queue's waiting entries wait, for the Overview; nil when
    /// nothing waits.
    var challengeQueueWaitReason: String? {
        switch challengeQueue.nextStep(sendingBlockedReason: outgoingSendBlockedReason, freeSlots: freeChallengeSlots) {
        case .idle:
            return nil
        case .wait(let reason):
            return reason
        case .send:
            return "sending next"
        }
    }

    /// Add players to the challenge queue, all with one clock, color and
    /// rated setting, and start sending. A player already queued, or with a
    /// challenge waiting for an answer, isn't added again. The bot must be
    /// Online.
    @discardableResult
    func enqueueChallenges(to players: [LichessBotChallengeQueue.Player], request: LichessBotOutgoingChallenge) throws -> LichessBotChallengeQueue.AddResult {
        guard runtime != nil, connection == .online else {
            throw LichessBotControllerError.notOnline
        }
        guard hasChallengeScope else {
            throw LichessBotControllerError.missingChallengeScope
        }
        let pendingIDs = Set(pendingChallenges.map { $0.username.lowercased() })
        let result = challengeQueue.add(players, request: request, pendingUserIDs: pendingIDs)
        let fields = ["rated": "\(request.rated)", "clock": request.clockText, "color": request.color.rawValue]
        for username in result.added {
            protocolLog.record(.challenge, "challenge queue: added \(username)", fields: fields)
        }
        for username in result.alreadyQueued {
            protocolLog.record(.challenge, "challenge queue: \(username) not added: already queued")
        }
        for username in result.alreadyPending {
            protocolLog.record(.challenge, "challenge queue: \(username) not added: a challenge to them is waiting for an answer")
        }
        var summary = "Queued \(result.added.count) challenge(s)"
        let duplicates = result.alreadyQueued + result.alreadyPending
        if !duplicates.isEmpty {
            summary += "; not added (already queued or challenged): \(duplicates.joined(separator: ", "))"
        }
        lastChallengeOutcome = summary
        scheduleChallengeQueuePump()
        return result
    }

    /// The Overview's per-entry Cancel. An entry already being sent still
    /// goes out; its challenge then shows as pending, with its own Cancel.
    func cancelQueuedChallenge(_ id: UUID) {
        guard let entry = challengeQueue.entries.first(where: { $0.id == id }) else { return }
        challengeQueue.remove(id)
        let whileSending = entry.status == .sending ? " while its challenge was being sent" : ""
        protocolLog.record(.challenge, "challenge queue: removed \(entry.username)\(whileSending)")
    }

    /// The Overview's Clear Queue, and going offline or quitting.
    func clearChallengeQueue(reason: String = "cleared by the operator") {
        guard !challengeQueue.isEmpty else { return }
        protocolLog.record(.challenge, "challenge queue: \(challengeQueue.entries.count) entr(ies) removed: \(reason)", fields: ["players": challengeQueue.entries.map(\.username).joined(separator: ",")])
        challengeQueue.removeAll()
    }

    /// Start the queue pump if an entry could be sent now. Deciding that
    /// needs no request, so the poll loop calls this every second, and every
    /// event that frees a slot calls it at once.
    private func scheduleChallengeQueuePump() {
        guard !challengeQueuePumpRunning,
              case .send = challengeQueue.nextStep(sendingBlockedReason: outgoingSendBlockedReason, freeSlots: freeChallengeSlots) else { return }
        challengeQueuePumpRunning = true
        let generation = runtimeGeneration
        Task {
            await pumpChallengeQueue(generation: generation)
        }
    }

    /// Send queued entries one at a time while slots are free. Each send is
    /// `sendChallenge`, so every check of a single send applies unchanged:
    /// online status, the concurrent-game and per-opponent limits, the bot
    /// limit refusal. Stops when nothing can be sent, when a 429 or a state
    /// change stops a send (that entry waits again in its place), or when
    /// the runtime it started under is gone (teardown cleared the queue).
    private func pumpChallengeQueue(generation generationAtStart: Int) async {
        // Every await can outlive this runtime; nothing is written after it.
        func current() -> Bool { runtimeGeneration == generationAtStart }
        defer {
            // Teardown clears the flag itself; a stale pump must not clear
            // the flag a newer runtime's pump set.
            if current() { challengeQueuePumpRunning = false }
        }
        while current() {
            // The gate's live phase, not the poll loop's copy: a 429 a
            // moment ago must stop the queue before the hold is in place.
            let phase = await gate.snapshot().phase
            guard current() else { return }
            let blocked = outgoingSendBlockedReason ?? Self.gateBlockedReason(phase)
            guard case .send(let entry) = challengeQueue.nextStep(sendingBlockedReason: blocked, freeSlots: freeChallengeSlots) else { return }
            if let until = botLimitEnds(entry.userID, now: Date()) {
                let reason = "at its bot-game limit until \(until.formatted(date: .omitted, time: .shortened))"
                challengeQueue.skip(entry.id, reason: reason)
                protocolLog.record(.challenge, "challenge queue: skipped \(entry.username): \(reason)")
                continue
            }
            challengeQueue.markSending(entry.id)
            let outcome: LichessBotChallengeQueue.SendOutcome
            do {
                try await sendChallenge(to: entry.username, request: entry.request, origin: .challengeQueue)
                outcome = .sent
            } catch {
                outcome = Self.queueOutcome(for: error)
            }
            guard current() else { return }
            challengeQueue.record(outcome, for: entry.id)
            switch outcome {
            case .sent:
                protocolLog.record(.challenge, "challenge queue: sent \(entry.username)")
            case .skipped(let reason):
                protocolLog.record(.challenge, "challenge queue: skipped \(entry.username): \(reason)")
            case .dropped(let reason):
                lastChallengeOutcome = "\(entry.username): not sent: \(reason)"
                protocolLog.record(.challenge, "challenge queue: dropped \(entry.username): \(reason)")
            case .stopped(let reason):
                protocolLog.record(.challenge, "challenge queue: stopped at \(entry.username), which waits again: \(reason)")
                return
            }
        }
    }

    /// How a failed queued send affects its entry (plan §7.3 A): reasons
    /// tied to the player skip it; a 429, a closed gate or a change of
    /// state stops the queue with the entry kept; anything else Lichess
    /// refused drops it.
    nonisolated static func queueOutcome(for error: Error) -> LichessBotChallengeQueue.SendOutcome {
        let text = safeDescription(error)
        if let controllerError = error as? LichessBotControllerError {
            switch controllerError {
            case .perOpponentGameLimit:
                return .skipped(reason: "already playing or challenging them (the per-opponent limit)")
            case .opponentOffline:
                return .skipped(reason: "offline")
            case .notOnline, .concurrentGameLimit, .missingChallengeScope, .noToken, .tokenInvalid, .tokenForWrongAccount, .notABot, .goingOnlineCancelled, .shutDownWhileGoingOnline:
                return .stopped(reason: text)
            case .botGameBudget(let block):
                // Lichess's pause, tied to this player being a bot: a human
                // further down the queue can still be challenged.
                return .skipped(reason: block.reason)
            case .noSuchPlayer, .chatNotSendable:
                return .dropped(reason: text)
            }
        }
        if error is LichessBotGateError || error is CancellationError {
            return .stopped(reason: text)
        }
        if case LichessBotAPIError.http(_, let message?) = error, let refusal = LichessBotBotLimitRefusal.parse(message) {
            return .skipped(reason: "at its bot-game limit until \(refusal.until.formatted(date: .omitted, time: .shortened))")
        }
        if case LichessBotAPIError.ownBotGameLimit(let refusal) = error {
            // DCM's limit, not this player's: only bots are refused, so a
            // human further down still goes out; the gate event recorded it.
            return .skipped(reason: LichessBotOwnBotGameLimit.pausedText(until: LichessBotOwnBotGameLimit(refusal).until, now: Date()))
        }
        return .dropped(reason: text)
    }

    // MARK: - Matchmaking (plan §7.3 B)

    enum MatchmakingPassOutcome: Equatable {
        case sent(username: String)
        /// Matchmaking may not send at all now.
        case blocked(reason: String)
        /// Every slot matchmaking may use is taken.
        case noOpenSlot
        case rateLimited(LichessBotMatchmakingRateLimiter.Decision)
        case noCandidate(String)
        case failed(String)
        /// Lichess refused the pick: that bot is at its bot-vs-bot daily
        /// limit until `until`. Recorded (`recordBotLimit`), so later picks
        /// pass over it; another bot may well be free.
        case opponentAtBotLimit(username: String, until: Date)
        /// A 429, the gate closing, or the runtime going away stopped the
        /// send.
        case stopped(String)

        var text: String {
            switch self {
            case .sent(let username):
                return "sent a challenge to \(username)"
            case .blocked(let reason):
                return "paused: \(reason)"
            case .noOpenSlot:
                return "every matchmaking slot is taken"
            case .rateLimited(.spacing(let until)):
                return "next send not before \(until.formatted(date: .omitted, time: .standard)) (spacing)"
            case .rateLimited(.hourlyCap(let until, let count)):
                return "\(count) challenges in the last hour, the cap; next at \(until.formatted(date: .omitted, time: .shortened))"
            case .rateLimited(.allowed):
                return "allowed"
            case .rateLimited(.offPeakPaused(let peakStartsAt)):
                return "off-peak rate is 0%; sending again at the peak window\(peakStartsAt.map { ", \($0.formatted(date: .omitted, time: .shortened))" } ?? "")"
            case .noCandidate(let detail):
                return detail
            case .failed(let detail):
                return "failed: \(detail)"
            case .opponentAtBotLimit(let username, let until):
                return "failed: \(username) is at Lichess' bot-vs-bot daily limit until \(until.formatted(date: .omitted, time: .shortened))"
            case .stopped(let detail):
                return "stopped: \(detail)"
            }
        }
    }

    private static let secondsPerHour: TimeInterval = 3600

    /// Slots Fill Open Slots may fill now: those outside the ones reserved
    /// for humans that no game, pending challenge or send holds. The sheet's
    /// default and its upper bound.
    var openSlotsToFill: Int {
        LichessBotMatchmaking.openSlots(
            maxConcurrentGames: settings.challenge.maxConcurrentGames,
            gamesReservedForHumans: settings.challenge.gamesReservedForHumans,
            fillMode: .everyFreeSlot,
            committed: committedGameSlots
        )
    }

    /// The Overview's Fill Open Slots, as the sheet asked for it: send
    /// matchmaking challenges, with matchmaking's criteria, even when
    /// matchmaking is off, until `request` is met. Runs in the background;
    /// `fillOpenSlotsRun` reports its progress and how it ended.
    func startFillingOpenSlots(_ request: LichessBotFillOpenSlotsRequest) {
        guard let startedAt = beginFillingOpenSlots(request) else { return }
        fillOpenSlotsTask = Task {
            await runFillingOpenSlots(request, startedAt: startedAt)
        }
    }

    /// Fill Open Slots, returning when the fill ends. With no request: a
    /// challenge for every slot open now, under the scheduled time limits.
    func fillOpenSlots(_ request: LichessBotFillOpenSlotsRequest? = nil) async {
        let request = request ?? LichessBotFillOpenSlotsRequest(count: openSlotsToFill, target: .challengesSent, overridesTimeLimits: false)
        guard let startedAt = beginFillingOpenSlots(request) else { return }
        await runFillingOpenSlots(request, startedAt: startedAt)
    }

    /// Marks a fill running, or returns nil when one may not start (one is
    /// running, the bot is offline, nothing to send). Running from here, so
    /// a second press can't start another fill before the first begins.
    private func beginFillingOpenSlots(_ request: LichessBotFillOpenSlotsRequest) -> Date? {
        guard !isFillingOpenSlots, runtime != nil, request.count >= 1 else { return nil }
        let startedAt = Date()
        fillOpenSlotsRun = .running(request, progress: LichessBotFillOpenSlotsProgress(), startedAt: startedAt, waiting: nil)
        return startedAt
    }

    /// Stop the running fill: challenges already sent stay pending, and a
    /// send under way completes first (see `runFillingOpenSlots`).
    func cancelFillingOpenSlots() {
        fillOpenSlotsTask?.cancel()
    }

    /// How often a fill starting games looks again while it waits for a
    /// free slot or for its pending challenges' answers.
    private nonisolated static let fillOpenSlotsPollInterval: Duration = .seconds(2)

    /// A fill starting games gives up after this many passes in a row that
    /// found no bot to challenge or whose send failed: past that, the
    /// online-bots list or Lichess is unlikely to change soon.
    private nonisolated static let fillOpenSlotsMaximumConsecutiveMisses = 5

    /// Sends go one at a time with matchmaking's spacing; the time-of-day
    /// hourly cap holds unless the request overrides it.
    ///
    /// Sending challenges, the fill ends when it has sent the count, when
    /// every slot is taken, or at the first outcome that isn't a send or a
    /// spacing wait (no candidate, the cap, a failure, a hold).
    ///
    /// Starting games, it waits instead for a free slot, for its pending
    /// challenges' answers and for the cap or the off-peak schedule, and
    /// tries again after a pass that found no bot or failed, up to
    /// `fillOpenSlotsMaximumConsecutiveMisses` in a row. A pick refused
    /// because that bot is at its daily limit isn't a miss: it picks again,
    /// and the refused bot is passed over from then on. It ends when that
    /// many of its challenges are accepted, or at a hold, a stop or a
    /// paused off-peak rate with no peak to wait for.
    ///
    /// Either way, Cancel or the bot going offline ends it.
    private func runFillingOpenSlots(_ request: LichessBotFillOpenSlotsRequest, startedAt: Date) async {
        let generationAtStart = runtimeGeneration
        func current() -> Bool { runtimeGeneration == generationAtStart }
        let startText = "Fill Open Slots started: \(Self.fillOpenSlotsGoalText(request)), \(request.overridesTimeLimits ? "time limits overridden" : "time limits in force")"
        protocolLog.record(.challenge, "matchmaking: \(startText)")
        SessionLogger.shared.log("[LICHESS-BOT] \(startText)")
        var consecutiveMisses = 0
        let reason: String
        fill: while true {
            // Teardown finished the fill when it ended the runtime.
            guard current(), case .running(_, let progress, _, _) = fillOpenSlotsRun else { return }
            guard !progress.isComplete(request) else {
                reason = request.target == .gamesStarted ? "every game asked for has started" : "sent every challenge asked for"
                break fill
            }
            guard !Task.isCancelled else {
                reason = "canceled"
                break fill
            }
            // Draining or going offline: no send could happen until the
            // operator goes online again, so the fill ends now rather than
            // sit out a wait that reads as if it will send.
            guard connection == .online else {
                reason = "stopped: the bot is no longer online"
                break fill
            }
            do {
                // Starting games: the next send waits for answers that could
                // finish the fill, and for a slot to put it in.
                if !progress.needsAnotherSend(request) {
                    try await waitFillingOpenSlots(.pendingAnswers, for: Self.fillOpenSlotsPollInterval)
                    continue fill
                }
                if request.target == .gamesStarted, openSlotsToFill < 1 {
                    try await waitFillingOpenSlots(.freeSlot, for: Self.fillOpenSlotsPollInterval)
                    continue fill
                }
                // An automatic pass may be deciding or sending; let it finish.
                while matchmakingPassRunning {
                    try await Task.sleep(for: .milliseconds(250))
                    guard current() else { return }
                }
                // The pass runs outside this task's cancellation: Cancel
                // must not abort a challenge request Lichess may already
                // have created, which would then be pending untracked. The
                // send itself notes the challenge in the fill's progress.
                let outcome = await Task {
                    await runMatchmakingPass(trigger: .fillOpenSlots, fillMode: .everyFreeSlot, limits: request.sendLimits)
                }.value
                guard current() else { return }
                setFillingOpenSlotsWait(nil)
                switch Self.fillOpenSlotsNextStep(after: outcome, target: request.target, consecutiveMisses: consecutiveMisses, now: Date()) {
                case .sendAgain:
                    consecutiveMisses = 0
                case .pickAnotherBot:
                    break
                case .wait(let wait, let until):
                    try await waitFillingOpenSlots(wait, for: .seconds(max(0, until.timeIntervalSinceNow)))
                case .retry(let until):
                    consecutiveMisses += 1
                    try await waitFillingOpenSlots(.retry(until: until, after: outcome.text), for: .seconds(max(0, until.timeIntervalSinceNow)))
                case .waitForFreeSlot:
                    try await waitFillingOpenSlots(.freeSlot, for: Self.fillOpenSlotsPollInterval)
                case .end(let text):
                    reason = Task.isCancelled ? "canceled" : text
                    break fill
                }
            } catch {
                // `Task.sleep` throws only on Cancel.
                guard current() else { return }
                reason = "canceled"
                break fill
            }
        }
        finishFillingOpenSlots(reason: reason)
    }

    /// What a fill does after a matchmaking pass.
    enum FillOpenSlotsStep: Equatable {
        case sendAgain
        /// The pick was a bot at its daily limit: pick again (after the
        /// spacing, which the refused send started) without counting a miss,
        /// since each refusal takes one bot out of the picks.
        case pickAnotherBot
        case wait(LichessBotFillOpenSlotsWait, until: Date)
        /// Try another pass then: the pass found no bot or failed.
        case retry(until: Date)
        case waitForFreeSlot
        case end(String)
    }

    /// The one decision of what a fill does after `outcome`: a send or a
    /// spacing wait always continue; starting games also waits out the cap,
    /// the off-peak schedule and a full house, and retries a pass that found
    /// no bot or failed until `fillOpenSlotsMaximumConsecutiveMisses` in a
    /// row, and picks again, without counting a miss, after a pick refused
    /// as at its bot's daily limit; everything else ends the fill with the
    /// outcome's text.
    nonisolated static func fillOpenSlotsNextStep(after outcome: MatchmakingPassOutcome, target: LichessBotFillOpenSlotsTarget, consecutiveMisses: Int, now: Date) -> FillOpenSlotsStep {
        let startingGames = target == .gamesStarted
        switch outcome {
        case .sent:
            return .sendAgain
        case .opponentAtBotLimit(_, let until) where startingGames && until > now:
            // Only while the limit is still ahead: the picks pass over the
            // bot until then. A time already past wouldn't exclude it, so the
            // same bot could be picked forever; that counts as a miss below.
            return .pickAnotherBot
        case .rateLimited(.spacing(let until)):
            return .wait(.sendLimit(until: until), until: until)
        case .rateLimited(.hourlyCap(let until, _)) where startingGames:
            return .wait(.sendLimit(until: until), until: until)
        case .rateLimited(.offPeakPaused(let peakStartsAt?)) where startingGames:
            return .wait(.sendLimit(until: peakStartsAt), until: peakStartsAt)
        case .noOpenSlot where startingGames:
            return .waitForFreeSlot
        case .noCandidate where startingGames, .failed where startingGames, .opponentAtBotLimit where startingGames:
            guard consecutiveMisses + 1 < fillOpenSlotsMaximumConsecutiveMisses else {
                return .end("gave up after \(fillOpenSlotsMaximumConsecutiveMisses) passes in a row without a send; the last: \(outcome.text)")
            }
            return .retry(until: now.addingTimeInterval(LichessBotMatchmaking.minimumSendSpacing))
        default:
            return .end(outcome.text)
        }
    }

    /// Shows what the running fill waits for, then sleeps `duration`, in
    /// slices of `fillOpenSlotsPollInterval` so a wait for the hourly cap or
    /// the peak window ends early when the bot stops being online (the loop
    /// then ends the fill). Throws on Cancel.
    private func waitFillingOpenSlots(_ wait: LichessBotFillOpenSlotsWait, for duration: Duration) async throws {
        setFillingOpenSlotsWait(wait)
        var remaining = duration
        while remaining > .zero, connection == .online {
            let slice = min(remaining, Self.fillOpenSlotsPollInterval)
            try await Task.sleep(for: slice)
            remaining -= slice
        }
    }

    /// The running fill's wait, its progress untouched; assigned only on a
    /// change, since every assignment redraws the Overview.
    private func setFillingOpenSlotsWait(_ wait: LichessBotFillOpenSlotsWait?) {
        guard case .running(let request, let progress, let startedAt, let current) = fillOpenSlotsRun, current != wait else { return }
        fillOpenSlotsRun = .running(request, progress: progress, startedAt: startedAt, waiting: wait)
    }

    /// The running fill's progress, changed by `change`. The one place the
    /// send path and the answer path write it.
    private func updateFillingOpenSlotsProgress(_ change: (inout LichessBotFillOpenSlotsProgress) -> Bool) {
        guard case .running(let request, var progress, let startedAt, let wait) = fillOpenSlotsRun, change(&progress) else { return }
        fillOpenSlotsRun = .running(request, progress: progress, startedAt: startedAt, waiting: wait)
    }

    /// "10 challenge(s)" or "10 game(s) to start".
    nonisolated static func fillOpenSlotsGoalText(_ request: LichessBotFillOpenSlotsRequest) -> String {
        switch request.target {
        case .challengesSent:
            return "\(request.count) challenge(s)"
        case .gamesStarted:
            return "\(request.count) game(s) to start"
        }
    }

    /// The one place a fill's end is recorded: the Overview's lines, the
    /// protocol log and the session log.
    private func finishFillingOpenSlots(reason: String) {
        guard case .running(let request, let progress, _, _) = fillOpenSlotsRun else { return }
        fillOpenSlotsRun = .finished(request, progress: progress, endedAt: Date(), reason: reason)
        fillOpenSlotsTask = nil
        let summary = "Fill Open Slots finished: \(Self.fillOpenSlotsTally(request, progress: progress)); \(reason)"
        matchmakingStatus = "\(Date().formatted(date: .omitted, time: .standard)) \(summary)"
        protocolLog.record(.challenge, "matchmaking: \(summary)")
        SessionLogger.shared.log("[LICHESS-BOT] \(summary)")
    }

    /// "sent 4 of 9", or "3 of 10 games started; 7 challenges sent, 2
    /// pending, 2 not accepted".
    nonisolated static func fillOpenSlotsTally(_ request: LichessBotFillOpenSlotsRequest, progress: LichessBotFillOpenSlotsProgress) -> String {
        switch request.target {
        case .challengesSent:
            return "sent \(progress.sent) of \(request.count)"
        case .gamesStarted:
            return "\(progress.accepted) of \(request.count) games started; \(progress.sent) challenges sent, \(progress.pendingChallengeIDs.count) pending, \(progress.unanswered) not accepted"
        }
    }

    /// Start an automatic pass when matchmaking is on and one is due. The
    /// common "every slot is taken" case is decided here without a request
    /// or a log line.
    private func startAutomaticMatchmakingPassIfDue() {
        let matchmaking = settings.matchmaking
        guard matchmaking.enabled, !matchmakingPassRunning, !isFillingOpenSlots,
              runtime != nil, connection == .online, !newGameHolds.isHolding, !oneGameRequested,
              !challengeQueue.hasEntriesToSend, Date() >= nextAutomaticMatchmakingPassAt else { return }
        let slots = LichessBotMatchmaking.openSlots(
            maxConcurrentGames: settings.challenge.maxConcurrentGames,
            gamesReservedForHumans: settings.challenge.gamesReservedForHumans,
            fillMode: matchmaking.fillMode,
            committed: committedGameSlots
        )
        guard slots > 0 else {
            // Assigned only on a change: every assignment redraws the
            // Overview, and this runs every poll.
            let text = MatchmakingPassOutcome.noOpenSlot.text
            if matchmakingStatus != text {
                matchmakingStatus = text
            }
            return
        }
        // Held until the pass reports, so the next poll can't start another.
        nextAutomaticMatchmakingPassAt = .distantFuture
        let generation = runtimeGeneration
        let settingsGeneration = matchmakingDecisionSettingsGeneration
        Task {
            let outcome = await runMatchmakingPass(trigger: .automaticPass, fillMode: matchmaking.fillMode, limits: .scheduled)
            // Teardown reset the schedule for the next runtime.
            guard runtimeGeneration == generation else { return }
            nextAutomaticMatchmakingPassAt = matchmakingDecisionSettingsGeneration == settingsGeneration
                ? Self.nextAutomaticPass(after: outcome, now: Date())
                : Date()
            let text = outcome.text
            matchmakingStatus = "\(Date().formatted(date: .omitted, time: .standard)) \(text)"
            if case .sent = outcome {
                lastLoggedAutomaticMatchmakingOutcome = nil
            } else if text != lastLoggedAutomaticMatchmakingOutcome {
                lastLoggedAutomaticMatchmakingOutcome = text
                protocolLog.record(.challenge, "matchmaking: \(text)")
            }
        }
    }

    /// When the next automatic pass may run after `outcome`.
    nonisolated static func nextAutomaticPass(after outcome: MatchmakingPassOutcome, now: Date) -> Date {
        switch outcome {
        case .sent, .noOpenSlot:
            // The rate limiter decides the spacing on the next pass.
            return now
        case .rateLimited(.spacing(let until)), .rateLimited(.hourlyCap(let until, _)):
            return until
        case .rateLimited(.allowed):
            return now
        case .rateLimited(.offPeakPaused):
            // Checked again shortly, without a request: the window or the
            // settings may change before its start.
            return now.addingTimeInterval(LichessBotMatchmaking.retryAfterUnproductivePass)
        case .blocked, .noCandidate, .failed, .opponentAtBotLimit, .stopped:
            return now.addingTimeInterval(LichessBotMatchmaking.retryAfterUnproductivePass)
        }
    }

    /// One matchmaking pass: at most one challenge, sent only if every
    /// condition holds before the send (plan §7.3 B). The conditions are
    /// checked again after the online-bots refresh, since that awaits.
    private func runMatchmakingPass(trigger: LichessBotMatchmakingTrigger, fillMode: LichessBotMatchmakingSettings.FillMode, limits: LichessBotMatchmakingSendLimits) async -> MatchmakingPassOutcome {
        guard !matchmakingPassRunning else { return .blocked(reason: "another matchmaking pass is running") }
        matchmakingPassRunning = true
        let generationAtStart = runtimeGeneration
        func current() -> Bool { runtimeGeneration == generationAtStart }
        defer {
            if current() { matchmakingPassRunning = false }
        }
        if let outcome = await matchmakingPrecheck(fillMode: fillMode, limits: limits) {
            return outcome
        }
        guard current() else { return .stopped("the bot went offline") }
        // A fetch already under way (the poll loop's, the Challenge sheet's)
        // is waited for, not skipped: deciding before it lands would, right
        // after going Online, find no list at all.
        if onlineBotsRefresh != nil || onlineBotsNeedMatchmakingRefresh(now: Date()) {
            await refreshOnlineBots()
            guard current() else { return .stopped("the bot went offline") }
            if let outcome = await matchmakingPrecheck(fillMode: fillMode, limits: limits) {
                return outcome
            }
            guard current() else { return .stopped("the bot went offline") }
        }
        guard onlineBotsFetchedAt != nil else {
            // No fetch has succeeded and none is under way: the last one
            // failed (its alarm has the error) and the retry interval hasn't
            // passed.
            guard let requestedAt = onlineBotsRequestedAt else {
                return .failed("the online-bots list has never been fetched")
            }
            let retryAt = requestedAt.addingTimeInterval(LichessBotMatchmaking.onlineBotsRetryInterval)
            return .failed("the last online-bots fetch failed (see Alarms); next try at \(retryAt.formatted(date: .omitted, time: .standard))")
        }
        let matchmaking = settings.matchmaking
        let now = Date()
        var generator = SystemRandomNumberGenerator()
        let result = LichessBotMatchmaking.pick(from: onlineBots, settings: matchmaking, ourPerfs: account?.perfs, context: matchmakingContext(now: now), using: &generator)
        let pick: LichessBotMatchmaking.Pick
        switch result {
        case .noTimeControl:
            return .failed("no time control is chosen in Settings ▸ Matchmaking")
        case .noCandidate(let clock, let bounds, let listed, let exclusions):
            return .noCandidate("no bot fits for \(clock.rawValue): \(listed) listed, rating window \(bounds.description(speed: clock.speed)); \(LichessBotMatchmaking.describe(exclusions))")
        case .picked(let picked):
            pick = picked
        }
        let speed = pick.clock.speed
        let rating = pick.rating
        protocolLog.record(.challenge, "matchmaking pick: \(pick.bot.username) (\(speed.rawValue) \(rating)) at \(pick.clock.rawValue), \(LichessBotMatchmaking.describeSelection(pick)); rating window \(pick.bounds.description(speed: speed)); excluded: \(LichessBotMatchmaking.describe(pick.exclusions))")
        let request = pick.clock.challenge(rated: matchmaking.rated, color: .random)
        let outcome = await sendMatchmakingChallenge(
            to: pick.bot.username, request: request, origin: .matchmaking(trigger: trigger, fillMode: fillMode, opponent: pick.bot))
        switch outcome {
        case .sent:
            protocolLog.record(.challenge, "matchmaking sent a challenge to \(pick.bot.username)", fields: ["clock": request.clockText, "rated": "\(request.rated)", "window": pick.bounds.description(speed: speed)])
            SessionLogger.shared.log("[LICHESS-BOT] matchmaking challenge sent to \(pick.bot.username) (\(speed.rawValue) \(rating)) at \(request.clockText) \(request.rated ? "rated" : "casual"); rating window \(pick.bounds.description(speed: speed))")
        default:
            protocolLog.record(.challenge, "matchmaking send to \(pick.bot.username) \(outcome.text)")
        }
        return outcome
    }

    /// Send one matchmaking challenge and note the attempt in the rate
    /// limiter: the one send path for a pass's pick and for the automatic
    /// casual resend, so both count against the hourly cap and the spacing
    /// the same way.
    private func sendMatchmakingChallenge(to username: String, request: LichessBotOutgoingChallenge, origin: ChallengeOrigin) async -> MatchmakingPassOutcome {
        let attemptAt = Date()
        let outcome: MatchmakingPassOutcome
        let reachedLichess: Bool
        do {
            try await sendChallenge(to: username, request: request, origin: origin)
            outcome = .sent(username: username)
            reachedLichess = true
        } catch {
            let text = Self.safeDescription(error)
            // Errors raised before the challenge is posted (offline, a limit,
            // the gate) cost no challenge; everything else reached Lichess.
            reachedLichess = !(error is LichessBotControllerError) && !(error is LichessBotGateError) && !(error is CancellationError)
            if error is LichessBotGateError || error is CancellationError {
                outcome = .stopped(text)
            } else if case LichessBotAPIError.http(_, let message?) = error, let refusal = LichessBotBotLimitRefusal.parse(message) {
                // `sendChallenge` recorded the limit; say plainly what it is.
                outcome = .opponentAtBotLimit(username: username, until: refusal.until)
            } else if case LichessBotAPIError.ownBotGameLimit(let refusal) = error {
                // The gate event recorded it; later passes stop at the
                // budget's `.lichessReportedLimit` until it ends.
                outcome = .blocked(reason: LichessBotOwnBotGameLimit.pausedText(until: LichessBotOwnBotGameLimit(refusal).until, now: Date()))
            } else {
                outcome = .failed("\(username): \(text)")
            }
        }
        matchmakingRateLimiter.recordAttempt(at: attemptAt, reachedLichess: reachedLichess)
        return outcome
    }

    /// Matchmaking's hourly cap at `now` by the peak window: the one value
    /// every send decision and the status line read.
    func matchmakingRate(now: Date) -> LichessBotMatchmakingSchedule.Rate {
        LichessBotMatchmakingSchedule.rate(settings: settings.matchmaking, now: now)
    }

    /// Whether a matchmaking send may happen now, and why not; nil when it
    /// may. Reads the gate's live phase.
    private func matchmakingPrecheck(fillMode: LichessBotMatchmakingSettings.FillMode, limits: LichessBotMatchmakingSendLimits) async -> MatchmakingPassOutcome? {
        if let outcome = await matchmakingSendConditionsBlock(fillMode: fillMode) {
            return outcome
        }
        let now = Date()
        let decision = matchmakingRateLimiter.decision(now: now, rate: matchmakingRate(now: now), minimumSpacing: LichessBotMatchmaking.minimumSendSpacing, limits: limits)
        guard decision == .allowed else { return .rateLimited(decision) }
        return nil
    }

    /// The part of `matchmakingPrecheck` before the send rate: the pass
    /// conditions (Online, no 429 hold, the gate open, the challenge scope,
    /// no Play One Game, the queue empty, bot games not paused by Lichess)
    /// and an open slot under `fillMode`. Nil when both hold. Reads
    /// the gate's live phase.
    private func matchmakingSendConditionsBlock(fillMode: LichessBotMatchmakingSettings.FillMode) async -> MatchmakingPassOutcome? {
        let phase = await gate.snapshot().phase
        let readAt = Date()
        let conditions = LichessBotMatchmaking.PassConditions(
            isOnline: runtime != nil && connection == .online,
            newGameHoldActive: newGameHolds.isHolding,
            gateOpen: phase == .open,
            hasChallengeScope: hasChallengeScope,
            playOneGameActive: oneGameRequested,
            queueHasEntriesToSend: challengeQueue.hasEntriesToSend,
            ownBotGameLimitUntil: ownBotGameLimitEnds(now: readAt),
            now: readAt
        )
        if let reason = LichessBotMatchmaking.passBlockedReason(conditions) {
            return .blocked(reason: reason)
        }
        let slots = LichessBotMatchmaking.openSlots(
            maxConcurrentGames: settings.challenge.maxConcurrentGames,
            gamesReservedForHumans: settings.challenge.gamesReservedForHumans,
            fillMode: fillMode,
            committed: committedGameSlots
        )
        guard slots > 0 else { return .noOpenSlot }
        return nil
    }

    /// What the candidate rules consult, from the controller's state now.
    private func matchmakingContext(now: Date) -> LichessBotMatchmaking.CandidateContext {
        var engaged = challengeQueue.activeUserIDs.union(casualResendWaitingOpponentIDs)
        for pending in pendingChallenges {
            engaged.insert(pending.username.lowercased())
        }
        for game in gamesInProgress {
            if let opponentID = game.opponent?.id {
                engaged.insert(opponentID.lowercased())
            }
        }
        return LichessBotMatchmaking.CandidateContext(
            ourAccountID: accountID,
            blockedUserIDs: Set(settings.challenge.blockedUserIDs.map { $0.lowercased() }),
            engagedUserIDs: engaged,
            notes: playerNotesWithLiveBotLimits,
            gamesTodayByOpponent: gamesTodayByOpponent,
            maxGamesPerBotOpponentPerDay: settings.challenge.maxGamesPerBotOpponentPerDay,
            opponentHistory: opponentHistory(now: now),
            now: now
        )
    }

    /// Declines in force and each opponent's latest contact
    /// (`LichessBotOpponentHistory`), from the challenge log's rows — live
    /// and rebuilt — and every game: filed, and live ones not yet filed.
    /// Built per pass: passes are minutes apart, and a fresh build can't
    /// drift from the records it reads.
    private func opponentHistory(now: Date) -> LichessBotOpponentHistory {
        let challengeRows = LichessBotChallengeLogRow.rows(ledger: challengeLedger, reconstruction: challengeHistory, pendingChallengeIDs: [])
        let contacts = gameStarts(filedRows: index?.rows ?? []).compactMap { start in
            start.opponentID.map { LichessBotOpponentHistory.GameStart(opponentID: $0, at: start.startedAt) }
        }
        return LichessBotOpponentHistory(challengeRows: challengeRows, gameStarts: contacts, now: now, settings: settings.matchmaking)
    }

    /// No fetch is under way, the online-bots list is older than
    /// matchmaking's refresh interval (or missing), and no fetch was tried
    /// within the retry interval.
    private func onlineBotsNeedMatchmakingRefresh(now: Date) -> Bool {
        guard onlineBotsRefresh == nil else { return false }
        if let fetchedAt = onlineBotsFetchedAt, now.timeIntervalSince(fetchedAt) < LichessBotMatchmaking.onlineBotsRefreshInterval {
            return false
        }
        if let requestedAt = onlineBotsRequestedAt, now.timeIntervalSince(requestedAt) < LichessBotMatchmaking.onlineBotsRetryInterval {
            return false
        }
        return true
    }

    /// While matchmaking is on and the bot is Online, keep the online-bots
    /// list on matchmaking's own cadence (plan §7.3 B). The fetch is
    /// recorded as under way before this returns, so neither the next poll
    /// nor a pass started meanwhile starts a second one; the pass waits for
    /// it.
    private func refreshOnlineBotsForMatchmakingIfDue() {
        guard settings.matchmaking.enabled, runtime != nil, connection == .online,
              onlineBotsNeedMatchmakingRefresh(now: Date()) else { return }
        onlineBotsRefreshTask()
    }

    /// A player declined one of DCM's challenges: matchmaking leaves them
    /// alone for the configured cool-down (plan §7.3 B). Recorded for every
    /// decline, including a `casual` decline of a rated challenge — except
    /// one that matchmaking resends as casual on its own
    /// (`fallBackToCasual`): that resend's answer decides, and a resend that
    /// is not sent records it then.
    private func recordDeclineCooldown(_ username: String) {
        let hours = settings.matchmaking.declineCooldownHours
        guard hours > 0 else { return }
        let userID = username.lowercased()
        guard var notes = playerNotes else {
            protocolLog.record(.anomaly, "\(userID) declined, but player notes aren't loaded; no decline cool-down recorded")
            return
        }
        let until = Date().addingTimeInterval(TimeInterval(hours) * Self.secondsPerHour)
        notes.recordDeclineCooldown(userID, until: until)
        playerNotes = notes
        savePlayerNotes(notes)
        protocolLog.record(.challenge, "\(userID) declined; matchmaking leaves them alone until \(until.formatted(date: .abbreviated, time: .standard))")
    }

    // MARK: - Matchmaking's casual resend (fallBackToCasual)

    /// A rated matchmaking challenge declined with Lichess's `casual`
    /// reason, to be sent again unrated.
    private struct MatchmakingCasualResend {
        let username: String
        /// Lowercased.
        let opponentID: String
        /// The bot as the pass that picked it saw it, for the candidate rules.
        let opponent: LichessBotUserSummary
        /// The fill mode of the pass that picked it, for the slot rule.
        let fillMode: LichessBotMatchmakingSettings.FillMode
        /// The declined challenge with `rated` false: the same clock and the
        /// same color asked for.
        let request: LichessBotOutgoingChallenge
    }

    /// The automatic casual resend that declining `pending` with
    /// `reasonKey` calls for, or nil when it calls for none: the setting is
    /// off, the reason isn't `casual` (by `LichessBotDeclineReason(lichessKey:)`,
    /// the one reading of Lichess's key), the challenge wasn't rated,
    /// or matchmaking didn't pick it. The operator's own challenges keep the
    /// manual offer, and the resend itself (unrated, and of its own origin)
    /// never qualifies, so at most one resend follows a rated challenge.
    private func matchmakingCasualResend(for pending: PendingChallenge, reasonKey: String?) -> MatchmakingCasualResend? {
        guard settings.matchmaking.fallBackToCasual,
              LichessBotDeclineReasonRecord(reasonKey: reasonKey) == .known(.casual),
              pending.request.rated,
              case .matchmaking(_, let fillMode, let opponent) = pending.origin else { return nil }
        var request = pending.request
        request.rated = false
        return MatchmakingCasualResend(
            username: pending.username, opponentID: pending.username.lowercased(),
            opponent: opponent, fillMode: fillMode, request: request)
    }

    /// Start the casual resend. Called from the decline's handler, which
    /// records no cool-down for it: the resend's own answer decides that,
    /// and a resend that can't be sent records it (see
    /// `fallBackFromMatchmakingCasualResend`).
    private func startMatchmakingCasualResend(_ resend: MatchmakingCasualResend) {
        // Until the resend holds the pass flag, a pass already running could
        // pick this bot: it has no cool-down and nothing pending now.
        casualResendWaitingOpponentIDs.insert(resend.opponentID)
        protocolLog.record(.challenge, "matchmaking: \(resend.username) declined rated (casual); resending as casual", fields: ["clock": resend.request.clockText, "color": resend.request.color.rawValue])
        SessionLogger.shared.log("[LICHESS-BOT] matchmaking: \(resend.username) declined rated (casual); resending as casual")
        let generation = runtimeGeneration
        Task {
            await sendMatchmakingCasualResend(resend, generation: generation)
        }
    }

    /// Send the casual resend as a matchmaking send: it waits for a running
    /// pass, holds the pass flag (so no pass or Fill Open Slots sends
    /// meanwhile, and the hourly cap can't be overrun by two sends deciding
    /// at once), checks what a pass checks for this bot, and sends through
    /// `sendMatchmakingChallenge`, which notes the attempt in the rate
    /// limiter. Anything that keeps it from being sent falls back to what
    /// the decline gets with the setting off.
    private func sendMatchmakingCasualResend(_ resend: MatchmakingCasualResend, generation generationAtStart: Int) async {
        // Every await can outlive this runtime.
        func current() -> Bool { runtimeGeneration == generationAtStart }
        while matchmakingPassRunning, current() {
            do {
                try await Task.sleep(for: .milliseconds(250))
            } catch {
                fallBackFromMatchmakingCasualResend(resend, reason: "cancelled while waiting for a matchmaking pass to finish", runtimeIsCurrent: current())
                return
            }
        }
        guard current() else {
            fallBackFromMatchmakingCasualResend(resend, reason: "the bot went offline", runtimeIsCurrent: false)
            return
        }
        casualResendWaitingOpponentIDs.remove(resend.opponentID)
        matchmakingPassRunning = true
        defer {
            // Teardown clears the flag itself; a stale resend must not clear
            // the flag a newer runtime's pass set.
            if current() { matchmakingPassRunning = false }
        }
        if let reason = await matchmakingCasualResendBlockedReason(resend) {
            fallBackFromMatchmakingCasualResend(resend, reason: reason, runtimeIsCurrent: current())
            return
        }
        guard current() else {
            fallBackFromMatchmakingCasualResend(resend, reason: "the bot went offline", runtimeIsCurrent: false)
            return
        }
        let outcome = await sendMatchmakingChallenge(to: resend.username, request: resend.request, origin: .matchmakingCasualResend)
        guard case .sent = outcome else {
            fallBackFromMatchmakingCasualResend(resend, reason: outcome.text, runtimeIsCurrent: current())
            return
        }
        lastChallengeOutcome = "\(resend.username): declined rated (casual); resent as casual"
        protocolLog.record(.challenge, "matchmaking resent a challenge to \(resend.username) as casual", fields: ["clock": resend.request.clockText, "rated": "\(resend.request.rated)", "color": resend.request.color.rawValue])
        SessionLogger.shared.log("[LICHESS-BOT] matchmaking challenge resent to \(resend.username) at \(resend.request.clockText) casual, as they asked")
    }

    /// Why the casual resend may not be sent now, or nil when it may: every
    /// check a pass makes before its send, applied to this bot — the pass
    /// conditions (Online, no 429 hold, the gate open, the challenge scope,
    /// no Play One Game, the queue empty, Lichess's daily bot-game limit),
    /// an open slot under the picking pass's fill mode, the hourly cap, and
    /// the candidate rules (the per-opponent daily limit, blocks, the bot
    /// limit, already engaged, the rating window) — except the spacing
    /// between sends. The spacing paces how fast matchmaking fills free
    /// slots and keeps a run of failures from looping quickly; this resend
    /// answers the bot's own request, once per rated challenge, so waiting
    /// out the spacing would only delay it. It still counts toward the
    /// spacing of the next pass, and toward the hourly cap.
    private func matchmakingCasualResendBlockedReason(_ resend: MatchmakingCasualResend) async -> String? {
        if let outcome = await matchmakingSendConditionsBlock(fillMode: resend.fillMode) {
            return outcome.text
        }
        let now = Date()
        let decision = matchmakingRateLimiter.decision(now: now, rate: matchmakingRate(now: now), minimumSpacing: LichessBotMatchmaking.minimumSendSpacing)
        switch decision {
        case .hourlyCap, .offPeakPaused:
            return MatchmakingPassOutcome.rateLimited(decision).text
        case .spacing, .allowed:
            break
        }
        let terms = LichessBotChallengeTerms(limitSeconds: resend.request.clockLimitSeconds, incrementSeconds: resend.request.clockIncrementSeconds, rated: resend.request.rated)
        let bounds = LichessBotMatchmaking.ratingBounds(settings: settings.matchmaking, ourPerfs: account?.perfs, speed: terms.speed)
        if let exclusion = LichessBotMatchmaking.exclusion(of: resend.opponent, terms: terms, bounds: bounds, context: matchmakingContext(now: now)) {
            return "\(resend.username) is no longer a candidate: \(exclusion.rawValue)"
        }
        return nil
    }

    /// The casual resend was not sent: answer the decline the way it is
    /// answered with the setting off — the decline cool-down and the manual
    /// Resend as Casual offer — and say why in the outcome line and both
    /// logs. Applied even when the runtime has gone, as the decline's own
    /// handler would have applied it.
    private func fallBackFromMatchmakingCasualResend(_ resend: MatchmakingCasualResend, reason: String, runtimeIsCurrent: Bool) {
        if runtimeIsCurrent {
            // Otherwise teardown already emptied the set for the next runtime.
            casualResendWaitingOpponentIDs.remove(resend.opponentID)
        }
        protocolLog.record(.challenge, "matchmaking: casual resend to \(resend.username) not sent: \(reason)")
        SessionLogger.shared.log("[LICHESS-BOT] matchmaking: casual resend to \(resend.username) not sent: \(reason); recording the decline cool-down and offering Resend as Casual")
        recordDeclineCooldown(resend.username)
        casualResendOffer = CasualResendOffer(username: resend.username, request: resend.request)
        lastChallengeOutcome = "\(resend.username): resending as casual failed: \(reason)"
    }

    // MARK: - Grid housekeeping

    func dismissFinishedGames() {
        games.removeAll { $0.isFinished && !activeGameIDs.contains($0.id) }
        if let focusedGameID, !games.contains(where: { $0.id == focusedGameID }) {
            self.focusedGameID = nil
        }
        updateAutoFollow()
    }

    func dismissGame(_ gameID: String) {
        guard !activeGameIDs.contains(gameID) else { return }
        games.removeAll { $0.id == gameID }
        updateAutoFollow()
    }

    func dismissAlarms() {
        alarms.removeAll()
        droppedAlarmCount = 0
    }

    // MARK: - Runtime construction

    /// Stop going online if the operator cancelled it or the bot shut down
    /// meanwhile. Called after every suspension of going online, up to the
    /// point where the runtime's tasks start: from there to Online nothing
    /// suspends, so a cancel is honoured before any stream opens or arrives
    /// once the bot is online, where Go Offline works as usual.
    private func throwIfGoingOnlineStopped(after step: LichessBotGoingOnlineStep) throws {
        if isShutDown {
            throw LichessBotControllerError.shutDownWhileGoingOnline
        }
        if goingOnlineCancelRequested {
            throw LichessBotControllerError.goingOnlineCancelled(step: step)
        }
    }

    /// Show `step` as what going online is doing, and let the services'
    /// hook see it. A suspension point: the caller checks
    /// `throwIfGoingOnlineStopped(after:)` once the step's work is done.
    private func beginGoingOnlineStep(_ step: LichessBotGoingOnlineStep) async {
        goingOnlineStep = step
        await services.goingOnlineStepBegan(step)
    }

    private func startRuntime(oneGame: Bool) async throws {
        try throwIfGoingOnlineStopped(after: .loadingPlayerNotes)
        let settings = self.settings
        let accountID = self.accountID
        await beginGoingOnlineStep(.readingToken)
        guard let token = try await readToken() else {
            throw LichessBotControllerError.noToken
        }
        try throwIfGoingOnlineStopped(after: .readingToken)
        await beginGoingOnlineStep(.takingInstanceLock)
        let directory = dataDirectory
        // On the journal queue, where the previous runtime's release runs,
        // so going straight back online never finds our own lock still held.
        let lock = try await journalQueue.run {
            try directory.createDirectories()
            return try LichessBotInstanceLock.acquire(at: directory.lockURL, holder: .current)
        }
        do {
            try throwIfGoingOnlineStopped(after: .takingInstanceLock)
            try await startRuntime(oneGame: oneGame, settings: settings, accountID: accountID, token: token, lock: lock)
        } catch {
            gateEventSink.value = nil
            journalQueue.enqueue("release the instance lock after a failed start") { lock.release() }
            throw error
        }
    }

    private func startRuntime(oneGame: Bool, settings settingsAtStart: LichessBotSettings, accountID: String, token: String, lock: LichessBotInstanceLock) async throws {
        let (stream, continuation) = AsyncStream<LichessBotControllerEvent>.makeStream()
        let time = LichessBotSystemTimeSource()
        let gate = self.gate
        runtimeGeneration += 1
        let generation = runtimeGeneration
        await beginGoingOnlineStep(.checkingRequestGate)
        if case .closed(let reason) = await gate.snapshot().phase {
            // Going online is the operator's explicit action after a
            // breaker trip (plan §5.4).
            protocolLog.record(.lifecycle, "reopening the request gate (closed: \(reason))")
            await gate.reopen()
        }
        try throwIfGoingOnlineStopped(after: .checkingRequestGate)
        gateEventSink.value = continuation
        let client = LichessBotAPIClient(
            baseURL: try LichessBotAPIClient.lichessBaseURL(),
            token: token,
            transport: services.makeTransport(),
            gate: gate,
            onRequest: { record in continuation.yield(.request(record)) }
        )

        // Verify the token and the account before holding any stream.
        await beginGoingOnlineStep(.verifyingToken)
        guard let info = try await client.testToken() else {
            throw LichessBotControllerError.tokenInvalid
        }
        try throwIfGoingOnlineStopped(after: .verifyingToken)
        guard info.userId == accountID else {
            throw LichessBotControllerError.tokenForWrongAccount(info.userId)
        }
        await beginGoingOnlineStep(.readingAccount)
        let account = try await client.account()
        try throwIfGoingOnlineStopped(after: .readingAccount)
        guard account.isBot else {
            throw LichessBotControllerError.notABot
        }
        self.account = account
        tokenState = .saved(info)

        // The model, before anything that talks to Lichess's streams: while
        // the bot is online a generation always exists, so no challenge is
        // ever accepted, declined for want of a model or sent before one is
        // ready (follow-lineage plan §3.10, OD-18). A failed build throws:
        // the bot stays offline with its error.
        let modelSource = settingsAtStart.model.source
        let modelStep = LichessBotGoingOnlineStep.preparingModel(modelSource, detail: "starting")
        await beginGoingOnlineStep(modelStep)
        let attempt = goingOnlineAttempt
        let slots = try await LichessBotModelSlots.prepare(
            for: settingsAtStart.model,
            provider: modelProvider,
            time: time,
            folderScanner: services.makeModelFolderScanner(),
            loader: services.modelFileLoader,
            log: { line in SessionLogger.shared.log(line) },
            progress: { [weak self] detail in
                Task { @MainActor in
                    self?.noteModelBuildProgress(detail, source: modelSource, attempt: attempt)
                }
            }
        )
        try throwIfGoingOnlineStopped(after: modelStep)
        await beginGoingOnlineStep(.startingSession)

        // The manager and reconciler read the runtime's settings through
        // this box. It becomes the controller's (so `apply` writes it) only
        // after the last stop check below, and is brought up to date there:
        // a cancelled start must leave no box behind with no runtime.
        let settingsBox = SyncBox(self.settings)
        let settingsProvider: @Sendable () async -> LichessBotSettings = { settingsBox.value }
        let recordStore = LichessBotRecordStore(directory: dataDirectory, journalQueue: journalQueue, indexQueue: fileQueue, ourAccountID: accountID)
        let journal = LichessBotJournalWriter(
            directory: dataDirectory,
            fileQueue: journalQueue,
            onWriteFailure: { gameID, error in continuation.yield(.journalWriteFailed(gameID: gameID, error: error.localizedDescription)) },
            onGameFinished: { gameID in continuation.yield(.gameFinished(gameID: gameID)) }
        )
        let manager = LichessBotSessionManager(
            accountAPI: client,
            gameAPI: client,
            gate: gate,
            slots: slots,
            ourAccountID: accountID,
            time: time,
            settingsProvider: settingsProvider,
            gameObserver: LichessBotGameObserverFanOut(observers: [journal, LichessBotControllerFeed(continuation: continuation)]),
            onEvent: { event in continuation.yield(.manager(event)) },
            pacingProvider: { [weak self] gameID in
                // No controller means the app is quitting: no pacing.
                await self?.pacingSnapshot(for: gameID) ?? LichessBotMovePacingSnapshot()
            },
            journalReader: { gameID in
                try await recordStore.resumedJournal(gameID: gameID)
            }
        )
        let reconciler = LichessBotReconciler(
            api: client,
            store: recordStore,
            time: time,
            settingsProvider: settingsProvider,
            // `self` is held strongly: a weak reference would need a made-up
            // answer for a missing controller. Teardown breaks the cycle — it
            // drops the runtime and cancels the reconciler's task, which
            // releases this closure.
            hasLiveFilingOwner: { [self] gameID in
                if await manager.hasSession(forGameID: gameID) {
                    return true
                }
                // Entries failed writes left in memory: filing now would file
                // a journal missing them (`retryHeldJournalEntries` hands the
                // game over once they are written).
                if journal.heldEntryCount(gameID: gameID) > 0 {
                    return true
                }
                return await isAwaitingPostGameChat(gameID)
            },
            onEvent: { event in continuation.yield(.reconciler(event)) }
        )
        if oneGame {
            await manager.setOneGameMode(true)
            try throwIfGoingOnlineStopped(after: .startingSession)
        }
        if newGameHolds.isHolding {
            await manager.setNewGameHold(true)
            try throwIfGoingOnlineStopped(after: .startingSession)
        }
        await beginGoingOnlineStep(.readingTodaysGames)
        await seedDailyCounts(manager: manager, store: recordStore)
        // The last suspension before the runtime's tasks start: from here to
        // Online nothing suspends, so nothing below can be cancelled.
        try throwIfGoingOnlineStopped(after: .readingTodaysGames)

        // Going online now resumes (or files) whatever the last run left;
        // until here a cancel or a failure left that report standing.
        leftoverGamesFromLastRun = []
        finishedGamesAwaitingFilingFromLastRun = []
        // Settings applied while going online (the model build, today's
        // games) reach the runtime: the box takes the settings in force now.
        // If the model source changed meanwhile, the first poll switches.
        let settings = self.settings
        settingsBox.value = settings
        self.settingsBox = settingsBox

        let sleepActivity = ProcessInfo.processInfo.beginActivity(
            // `.userInitiated` alone already includes idle-sleep prevention;
            // the variant that allows idle sleep is its own option.
            options: settings.connection.preventSleepWhileOnline ? [.userInitiated] : [.userInitiatedAllowingIdleSystemSleep],
            reason: "Lichess bot online"
        )
        // After a wake, connections held across sleep are usually dead:
        // reopen every game stream at once instead of waiting for each
        // watchdog (plan E34).
        let wakeObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didWakeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                await self?.handleWake()
            }
        }

        var tasks: [Task<Void, Never>] = []
        tasks.append(Task { [weak self] in
            for await event in stream {
                // Events still queued when this runtime was torn down are
                // dropped: they describe a runtime that no longer exists.
                guard let self, self.runtimeGeneration == generation else { break }
                self.handle(event)
            }
        })
        tasks.append(Task {
            await manager.run()
        })
        tasks.append(Task {
            await reconciler.run()
        })
        tasks.append(Task { [weak self] in
            await self?.pollLoop(slots: slots, manager: manager, generation: generation)
        })
        tasks.append(Task { [weak self] in
            // Launch recovery (plan §10.2): after the event stream has had
            // time to replay `gameStart`s, every journal left in InProgress/
            // is handed to the reconciler, which leaves live games to their
            // sessions and finalizes the rest.
            do {
                try await Task.sleep(for: .seconds(30))
            } catch {
                return
            }
            await self?.recoverLeftoverJournals(store: recordStore, reconciler: reconciler)
        })

        runtime = Runtime(
            client: client, manager: manager, slots: slots, reconciler: reconciler,
            recordStore: recordStore, journal: journal, lock: lock, continuation: continuation,
            tasks: tasks, sleepActivity: sleepActivity, wakeObserver: wakeObserver
        )
    }

    /// A model-build progress report from going-online attempt `attempt`.
    /// Applied only while that attempt is still preparing the model: the
    /// hops that carry these are not ordered with each other or with the
    /// end of going online.
    private func noteModelBuildProgress(_ detail: String, source: LichessBotModelSourceKind, attempt: Int) {
        guard attempt == goingOnlineAttempt, connection == .connecting, case .preparingModel = goingOnlineStep else { return }
        goingOnlineStep = .preparingModel(source, detail: detail)
    }

    /// Seed today's game counts from the records and leftover journals, so
    /// the daily limits (including the bot-pair stop short of Lichess's cap)
    /// survive going offline, relaunching or crashing (plan §7).
    /// Also tells the manager which games have a journal left from before
    /// this runtime: their `gameStart`s (replayed by Lichess on connect)
    /// resume them rather than start them.
    private func seedDailyCounts(manager: LichessBotSessionManager, store: LichessBotRecordStore) async {
        let leftovers: [String: Date]
        do {
            leftovers = try await store.inProgressJournalCreationDates()
        } catch {
            raiseAlarm("Listing the journals left from before going online failed: \(Self.safeDescription(error)); games still live on Lichess show as new games and daily limits count from now")
            return
        }
        await manager.setResumableGames(leftovers)
        do {
            assignIndex(try await store.loadIndexSnapshot())
            // The index shown: this load's, or a newer one that landed first.
            let today = (index?.rows ?? []).filter { Calendar.current.isDateInToday($0.createdAt) }
            var opponents: [String: String] = [:]
            for row in today {
                if let opponentID = row.opponentID {
                    opponents[row.gameID] = opponentID
                }
            }
            let todaysLeftovers = leftovers.filter { Calendar.current.isDateInToday($0.value) }.map(\.key)
            let earlierLeftovers = Set(leftovers.filter { !Calendar.current.isDateInToday($0.value) }.map(\.key))
            await manager.seedDailyCounts(gameIDs: today.map(\.gameID) + todaysLeftovers, opponentByGame: opponents, earlierDayGameIDs: earlierLeftovers)
        } catch {
            raiseAlarm("Seeding today's game counts failed: \(Self.safeDescription(error)); daily limits count from now")
        }
    }

    private func handleWake() async {
        guard let manager = runtime?.manager else { return }
        protocolLog.record(.lifecycle, "system woke; reopening game streams")
        await manager.resyncAllSessions(reason: "the Mac woke from sleep")
    }

    /// The settings the running bot reads, updated whenever settings change.
    private var settingsBox: SyncBox<LichessBotSettings>?

    private func stopRuntime(reason: String) {
        guard runtime != nil else { return }
        protocolLog.record(.lifecycle, "offline: \(reason)")
        SessionLogger.shared.log("[LICHESS-BOT] offline: \(reason)")
        tearDownRuntime(reason: reason)
        connection = .offline
        finishing = nil
    }

    /// Stop because something went wrong; stay in Error until the operator
    /// acts (plan §13).
    private func failRuntime(_ reason: String) {
        guard runtime != nil else { return }
        raiseAlarm("Bot stopped: \(reason)")
        protocolLog.record(.lifecycle, "error: \(reason)")
        tearDownRuntime(reason: reason)
        connection = .error(LichessBotRedaction.redact(reason))
        finishing = nil
        completeQuitIfPending(quit: true)
    }

    private func tearDownRuntime(reason: String = "offline") {
        guard let runtime else { return }
        self.runtime = nil
        runtimeGeneration += 1
        settingsBox = nil
        gateEventSink.value = nil
        for pending in pendingChallenges {
            withdraw(challengeID: pending.id, client: runtime.client, reason: .goingOffline)
            resolveChallengeOutcome(challengeID: pending.id, .canceled)
        }
        pendingChallenges = []
        // No send of this runtime can be matched to an echo any more.
        challengeLogRecorder.writeAllHeldEchoes()
        for (gameID, retry) in heldJournalRetries {
            retry.cancel()
            let held = runtime.journal.heldEntryCount(gameID: gameID)
            if held > 0 {
                raiseAlarm("Game \(gameID): \(held) journal entr(ies) that failed writes left in memory are lost (the bot went offline before they could be written). Its record is built from Lichess's export where the journal falls short.")
            }
        }
        heldJournalRetries = [:]
        clearChallengeQueue(reason: "offline: \(reason)")
        // Work tied to the old runtime checks its generation and leaves
        // these alone; they are reset here for the next runtime.
        challengeQueuePumpRunning = false
        matchmakingPassRunning = false
        casualResendWaitingOpponentIDs = []
        fillOpenSlotsTask?.cancel()
        finishFillingOpenSlots(reason: "stopped: the bot went offline")
        fillOpenSlotsTask = nil
        pendingOpponentStatusRefresh?.cancel()
        pendingOpponentStatusRefresh = nil
        pendingOpponentStatuses = LichessBotPendingOpponentStatuses()
        nextAutomaticMatchmakingPassAt = .distantPast
        lastLoggedAutomaticMatchmakingOutcome = nil
        matchmakingStatus = nil
        oneGameRequested = false
        drainRequested = false
        acceptedAwaitingStartIDs = []
        gamesTodayByOpponent = [:]
        if !gamesAwaitingPostGameChat.isEmpty {
            protocolLog.record(.game, "offline with \(gamesAwaitingPostGameChat.count) finished game(s) not yet filed; recovery files them when the bot next goes online", fields: ["games": gamesAwaitingPostGameChat.sorted().joined(separator: ",")])
        }
        // The ids belong to this runtime's reconciler; a later drain must not
        // enqueue games that recovery has since filed.
        gamesAwaitingPostGameChat = []
        gamesFiledBeforeTheirChatFetches = []
        // Likewise the reconciler's view of what is unreconciled: the next
        // runtime's recovery derives it afresh from the journals left.
        unreconciledGameIDs = []
        isFilingRecords = false
        let manager = runtime.manager
        for task in runtime.tasks {
            task.cancel()
        }
        Task {
            await manager.abandonAllSessions()
        }
        runtime.continuation.finish()
        NSWorkspace.shared.notificationCenter.removeObserver(runtime.wakeObserver)
        ProcessInfo.processInfo.endActivity(runtime.sleepActivity)
        let lock = runtime.lock
        // On the journal queue, so the lock is held until every journal
        // append this runtime already queued has run. A queue already closed
        // by `shutdown` refuses it; the lock's deinit releases it then.
        journalQueue.enqueue("release the instance lock (\(reason))") { lock.release() }
        for game in games where activeGameIDs.contains(game.id) {
            game.markSessionEnded(reason)
        }
        // Sessions ended by the teardown never send `gameSessionEnded`;
        // settle their start alerts so no fact left waiting completes later.
        for gameID in activeGameIDs {
            gameStartAlertTracker.sessionEnded(gameID: gameID)
        }
        activeGameIDs.removeAll()
        updateAutoFollow()
        gateSnapshot = nil
        generation = nil
        modelInUse = nil
        modelRefreshFailure = nil
        lineageFollowStatus = nil
    }

    /// The Overview's "Check Now" for the follow-lineage source (plan
    /// OD-12): check the followed lineage at once, under every rule the
    /// poll's checks follow, and build a newer file if there is one. A
    /// failure raises an alarm; the poll loop's own backoff is untouched.
    func checkFollowedLineageNow() async {
        guard let runtime else { return }
        let generationAtStart = runtimeGeneration
        let slots = runtime.slots
        let model = settings.model
        do {
            try await slots.checkLineageNow(for: model)
        } catch {
            guard runtimeGeneration == generationAtStart else { return }
            raiseAlarm("Lineage check failed: \(Self.safeDescription(error))")
        }
        guard runtimeGeneration == generationAtStart else { return }
        let shown = await slots.shown
        guard runtimeGeneration == generationAtStart else { return }
        generation = shown.generation
        modelInUse = shown.lastSwitch
        lineageFollowStatus = shown.lineageFollowStatus
    }

    /// "<source> <model_id>", plus the file's step and its run's cumulative
    /// step for a generation whose file records its lineage: how the session
    /// log names the model a game starts with.
    static func describeModel(_ generation: LichessBotGenerationInfo) -> String {
        var text = "\(generation.sourceKind.rawValue) \(generation.modelID)"
        if let lineage = generation.lineage {
            text += " step=\(generation.trainingStep.map(String.init) ?? "-") cum=\(lineage.cumTrainerStep.map(String.init) ?? "null")"
        }
        return text
    }

    private func pollLoop(slots: LichessBotModelSlots, manager: LichessBotSessionManager, generation runtimeGenerationAtStart: Int) async {

        var nextModelRefreshAt = Date.distantPast
        var consecutiveModelRefreshFailures = 0
        // The model settings this loop last saw. Any change is acted on at
        // the next tick (a source switch builds at once rather than up to a
        // refresh interval later), and is a new attempt, not a continued
        // failure.
        var lastSeenModelSettings = settings.model
        // Every await can outlive this runtime; nothing is written after it.
        func current() -> Bool { runtimeGeneration == runtimeGenerationAtStart }
        while !Task.isCancelled {
            let snapshot = await gate.snapshot()
            guard current() else { return }
            gateSnapshot = snapshot
            let shown = await slots.shown
            guard current() else { return }
            generation = shown.generation
            if shown.lastSwitch != modelInUse {
                modelInUse = shown.lastSwitch
            }
            if shown.lineageFollowStatus != lineageFollowStatus {
                lineageFollowStatus = shown.lineageFollowStatus
            }
            let accepted = await manager.acceptedAwaitingStartIDs()
            guard current() else { return }
            if accepted != acceptedAwaitingStartIDs {
                acceptedAwaitingStartIDs = accepted
                finishIfDrained()
            }
            let todays = await manager.todaysGamesByOpponent()
            guard current() else { return }
            if todays != gamesTodayByOpponent {
                gamesTodayByOpponent = todays
            }
            if newGameHolds.isHolding {
                await releaseExpiredHolds()
                guard current() else { return }
            }
            let timeout = settings.challenge.outgoingChallengeTimeoutSeconds
            if timeout > 0 {
                let now = Date()
                let expired = pendingChallenges.filter {
                    !autoWithdrawAttemptedChallengeIDs.contains($0.id) && now.timeIntervalSince($0.sentAt) >= TimeInterval(timeout)
                }
                for pending in expired {
                    autoWithdrawAttemptedChallengeIDs.insert(pending.id)
                    protocolLog.record(.challenge, "withdrawing unanswered challenge to \(pending.username) after \(timeout) s")
                    await cancelChallenge(id: pending.id, reason: .unansweredTimeout(seconds: timeout))
                    guard current() else { return }
                }
            }
            challengeLogRecorder.writeExpiredEchoes()
            if settings.model != lastSeenModelSettings {
                // A new attempt for the new settings: the last failure (its
                // text and retry time) was about the old ones.
                lastSeenModelSettings = settings.model
                consecutiveModelRefreshFailures = 0
                nextModelRefreshAt = .distantPast
                modelRefreshFailure = nil
            }
            if Date() >= nextModelRefreshAt {
                // A source switch or a refresh builds here, inside this
                // await, as a live-trainer rebuild always has: games, challenge
                // answers and the manager read `slots.current`, which the
                // slots keep serving meanwhile; this loop's other work waits.
                let modelSettings = settings.model
                do {
                    try await slots.refreshIfDue(for: modelSettings)
                    guard current() else { return }
                    consecutiveModelRefreshFailures = 0
                    modelRefreshFailure = nil
                    nextModelRefreshAt = Date().addingTimeInterval(TimeInterval(LichessBotLimits.modelRefreshPollSeconds))
                } catch {
                    guard current() else { return }
                    // Each failure rebuilds a network; back off so a missing
                    // or broken source isn't retried (and alarmed) every poll.
                    // The playing generation keeps serving games.
                    let delay = LichessBotBackoff.seconds(Self.modelRefreshBackoff.delay(attempt: consecutiveModelRefreshFailures, unitRandom: Double.random(in: 0...1)))
                    consecutiveModelRefreshFailures += 1
                    let retryAt = Date().addingTimeInterval(delay)
                    nextModelRefreshAt = retryAt
                    let text = Self.safeDescription(error)
                    modelRefreshFailure = LichessBotModelRefreshFailure(text: text, retryAt: retryAt)
                    protocolLog.record(.anomaly, String(format: "model refresh retry in %.0f s", delay))
                    raiseAlarm("Model refresh failed: \(text)")
                }
            }
            pruneFinishedGames()
            // Each starts its own task when due, so a send or a fetch never
            // holds up this loop.
            scheduleChallengeQueuePump()
            startAutomaticMatchmakingPassIfDue()
            refreshOnlineBotsForMatchmakingIfDue()
            refreshPendingOpponentStatusesIfDue()
            do {
                try await Task.sleep(for: .seconds(1))
            } catch {
                return
            }
        }
    }

    /// Retry spacing after a failed model refresh.
    private static let modelRefreshBackoff = LichessBotBackoff(initial: .seconds(30), multiplier: 2, cap: .seconds(900))

    private func recoverLeftoverJournals(store: LichessBotRecordStore, reconciler: LichessBotReconciler) async {
        do {
            // Every leftover goes to the reconciler, which alone decides:
            // it leaves a game to its live owner (a session playing or
            // starting it, or a post-game chat wait) and recognizes one
            // already filed.
            let leftovers = try await store.inProgressGameIDs()
            for gameID in leftovers {
                await reconciler.enqueue(gameID: gameID)
            }
            if !leftovers.isEmpty {
                protocolLog.record(.game, "launch recovery: \(leftovers.count) leftover journal(s) handed to the reconciler", fields: ["games": leftovers.joined(separator: ",")])
            }
        } catch {
            raiseAlarm("Launch recovery could not list leftover journals: \(error.localizedDescription)")
        }
    }

    /// Load the finished-games index (for head-to-head records). Works
    /// offline too: the records are on disk.
    func refreshIndex() async {
        let store = runtime?.recordStore
            ?? LichessBotRecordStore(directory: dataDirectory, journalQueue: journalQueue, indexQueue: fileQueue, ourAccountID: accountID)
        do {
            assignIndex(try await store.loadIndexSnapshot())
        } catch {
            raiseAlarm("Loading the games index failed: \(error.localizedDescription)")
        }
    }

    /// The one way `index` is set: a snapshot older than the one shown
    /// (`LichessBotIndex.Snapshot`) is dropped, so a load queued before a
    /// filing can't land after the filing's index and hide the new game.
    private func assignIndex(_ snapshot: LichessBotIndex.Snapshot) {
        guard snapshot.sequence > shownIndexSequence else {
            SessionLogger.shared.log("[LICHESS-BOT] index snapshot \(snapshot.sequence) (\(snapshot.file.rows.count) rows) is older than the one shown (\(shownIndexSequence)); not shown")
            return
        }
        shownIndexSequence = snapshot.sequence
        index = snapshot.file
    }

    private func pruneFinishedGames() {
        let retention = TimeInterval(settings.display.finishedGameRetentionMinutes * 60)
        let now = Date()
        // The followed game stays while its hold keeps it on screen.
        let heldGameID = autoFollowHold?.gameID
        // Built aside and assigned only when something goes: an in-place
        // `removeAll` on an observed property tells every view reading
        // `games` it changed even when it removes nothing, and this runs on
        // every poll.
        let kept = games.filter { game in
            guard let finishedAt = game.finishedAt, !activeGameIDs.contains(game.id) else { return true }
            return now.timeIntervalSince(finishedAt) < retention || game.id == focusedGameID || game.id == heldGameID
        }
        guard kept.count != games.count else { return }
        games = kept
        updateAutoFollow()
    }

    // MARK: - Event handling (main actor)

    private func handle(_ event: LichessBotControllerEvent) {
        switch event {
        case .game(let gameID, let gameEvent):
            // Only a session start lists a game: a late event for a game that
            // was dismissed or pruned must not bring it back (the journal
            // records every event regardless).
            listedGame(gameID)?.apply(gameEvent)
            // A `gameFull` may have just named the opponent.
            noteGameStartAlertOpponent(gameID: gameID)
            // A final state may have just finished the followed game.
            updateAutoFollow()
            switch gameEvent {
            case .stoppedMoving(let reason):
                // Plan §6.1 B: never race another client. That game stops
                // moving; the others finish, then the bot goes offline
                // (no automatic action abandons a game).
                raiseAlarm("Game \(gameID) stopped moving: \(reason); no new games until you go online; the other games continue")
                Task {
                    await holdNewGames(.gameStoppedMoving, until: .whenOperatorGoesOnline)
                }
            case .movePostFailed:
                if movePostFailureBreaker.note(at: Date()) {
                    let breaker = settings.breakers.movePostFailures
                    Task {
                        await tripBreaker(.movePostFailures, resumesAutomatically: breaker.resumesAutomatically, resumeAfterMinutes: breaker.resumeAfterMinutes,
                                          detail: "\(breaker.count) move posts got no answer within \(breaker.windowMinutes) min; moves keep being retried")
                    }
                }
            case .finished(let status, _, _):
                if let ourScore = listedGame(gameID)?.ourScore,
                   lostOnTimeBreaker.noteFinished(gameID: gameID, lostOnTime: LichessBotGameEnding.isTimeForfeitLoss(status: status.raw, ourScore: ourScore)) {
                    let breaker = settings.breakers.lostOnTime
                    Task {
                        await tripBreaker(.lostOnTime, resumesAutomatically: breaker.resumesAutomatically, resumeAfterMinutes: breaker.resumeAfterMinutes,
                                          detail: "\(breaker.count) games lost on time among the last \(breaker.windowGames)")
                    }
                }
            case .tokenRejected(let detail):
                failRuntime("Lichess rejected the token: \(detail)")
            default:
                break
            }
        case .request(let record):
            protocolLog.record(.request, Self.describe(record), gameID: record.gameID)
            if let gameID = record.gameID {
                listedGame(gameID)?.applyRequest(record)
                if let journal = runtime?.journal {
                    Task {
                        await journal.recordRequest(record)
                    }
                }
            }
        case .manager(let managerEvent):
            handle(managerEvent)
        case .gate(let gateEvent):
            handle(gateEvent)
        case .reconciler(let reconcilerEvent):
            handle(reconcilerEvent)
        case .journalWriteFailed(let gameID, let error):
            raiseAlarm("Journal write failed for game \(gameID): \(error)")
            retryHeldJournalEntries(gameID)
        case .gameFinished(let gameID):
            if let reconciler = runtime?.reconciler {
                if drainRequested || finishing != nil {
                    // Going offline or quitting: file once the last
                    // request (the goodbye) has landed.
                    gamesFiledBeforeTheirChatFetches.insert(gameID)
                    Task {
                        await reconciler.enqueue(gameID: gameID, after: .seconds(5))
                    }
                } else {
                    // File after the last post-game chat fetch, so the
                    // record includes everything said after the game.
                    gamesAwaitingPostGameChat.insert(gameID)
                }
            }
            schedulePostGameChatFetches(gameID)
        }
    }

    private func handle(_ event: LichessBotManagerEvent) {
        switch event {
        case .eventStreamOpened(let attempt):
            protocolLog.record(.stream, "event stream opened", fields: ["attempt": "\(attempt)"])
            eventStreamOpensSinceOnline += 1
            if eventStreamOpensSinceOnline > 1, reconnectStormBreaker.note(at: Date()) {
                let breaker = settings.breakers.reconnectStorm
                Task {
                    await tripBreaker(.reconnectStorm, resumesAutomatically: breaker.resumesAutomatically, resumeAfterMinutes: breaker.resumeAfterMinutes,
                                      detail: "the event stream reconnected \(breaker.count) times within \(breaker.windowMinutes) min")
                }
            }
        case .eventStreamEnded(let reason):
            protocolLog.record(.stream, "event stream ended: \(reason)")
        case .takeoverSuspected(let count):
            // The manager stops itself next; its `.stopped` puts the bot in
            // Error.
            raiseAlarm("Another client appears to be using this token (\(count) immediate closes)")
        case .tokenRejected(let detail):
            failRuntime("Lichess rejected the token: \(detail)")
        case .challengeArrived(let challenge):
            let challengeID = challenge.id
            let snapshot = LichessBotChallengeSnapshot(challenge)
            if LichessBotChallengeAlert.isOwnOutgoingEcho(challengerID: challenge.challenger.id, ourAccountID: accountID) {
                challengeLogRecorder.noteOwnEcho(snapshot)
            } else {
                challengeLogRecorder.noteIncomingChallenge(snapshot)
            }
            // Settings are read here, on arrival, so a changed tone applies
            // to the very next challenge.
            let soundName = LichessBotChallengeAlert.soundName(
                challengerID: challenge.challenger.id,
                challengerTitle: challenge.challenger.title,
                ourAccountID: accountID,
                alerts: settings.alerts
            )
            if let soundName {
                do {
                    try LichessBotSystemSounds.play(named: soundName)
                } catch {
                    protocolLog.record(.anomaly, "challenge alert failed: \(error.localizedDescription)", fields: ["challenge": challengeID])
                }
            }
        case .challengeDecision(let challengeID, let challengerID, let decision):
            protocolLog.record(.challenge, "\(challengerID): \(Self.describe(decision))", fields: ["challenge": challengeID])
            if !LichessBotChallengeAlert.isOwnOutgoingEcho(challengerID: challengerID, ourAccountID: accountID) {
                recordChallengeEvent(.incomingDecided(challengeID: challengeID, decision: LichessBotIncomingDecisionRecord(decision)))
            }
            if decision == .accept {
                // Fetch before the game starts, so it never competes
                // with a move (plan §14.3b).
                loadOpponentProfile(challengerID)
            }
        case .challengeResponseRetrying(let challengeID, let response, let attempt, let delay, let error):
            protocolLog.record(.anomaly, Self.describeRetry(of: response, attempt: attempt, delay: delay, error: error), fields: ["challenge": challengeID])
        case .challengeResponseFailed(let challengeID, let error):
            protocolLog.record(.anomaly, "challenge response failed: \(error)", fields: ["challenge": challengeID])
            recordChallengeEvent(.incomingResponseFailed(challengeID: challengeID, error: LichessBotRedaction.redact(error)))
        case .challengeAnsweredOnStream(let reference, let answer):
            switch answer {
            case .declined:
                recordChallengeEvent(.declinedOnLichess(
                    challengeID: reference.id,
                    reason: LichessBotDeclineReasonRecord(reasonKey: reference.declineReasonKey),
                    text: reference.declineReason))
            case .canceled:
                recordChallengeEvent(.canceledOnLichess(challengeID: reference.id))
            }
        case .gameStartReceived(let info):
            gameOriginResolver.noteGameStart(info)
            challengeLogRecorder.noteGameStart(gameID: info.gameId)
        case .gameSessionStarted(let gameID, let generation, let origin):
            if let pending = pendingChallenges.first(where: { $0.id == gameID }) {
                // The accepted challenge's game can start before the
                // manager was told about the challenge.
                lastChallengeOutcome = "\(pending.username): accepted"
                pendingChallenges.removeAll { $0.id == gameID }
                resolveChallengeOutcome(challengeID: gameID, .accepted)
                if let manager = runtime?.manager {
                    Task { await manager.clearOutgoingChallenge(id: gameID) }
                }
            }
            activeGameIDs.insert(gameID)
            // Counted from here as a game in progress, not as starting.
            acceptedAwaitingStartIDs.remove(gameID)
            listStartedGame(gameID, origin: origin)
            // Before the origin is decided below, so a decision made now
            // reaches the alert tracker.
            let isNewGame: Bool
            if case .new = origin {
                isNewGame = true
            } else {
                isNewGame = false
            }
            gameStartAlertTracker.sessionStarted(gameID: gameID, isNewGame: isNewGame)
            let recordedOrigin: LichessBotGameOrigin?
            if case .resumed(let journal) = origin {
                recordedOrigin = journal.recordedOrigin
            } else {
                recordedOrigin = nil
            }
            switch gameOriginResolver.sessionStarted(gameID: gameID, recordedOrigin: recordedOrigin, ledger: challengeLedger) {
            case .alreadyRecorded(let recorded):
                listedGame(gameID)?.setOrigin(recorded)
                noteGameStartAlertOrigin(recorded, gameID: gameID)
            case .decided(let decided):
                writeGameOrigin(decided, gameID: gameID)
            case .waiting:
                break
            }
            // A game this launch already followed may know its players.
            noteGameStartAlertOpponent(gameID: gameID)
            updateAutoFollow()
            self.generation = generation
            let modelFields = ["model": generation.modelID, "generation": "\(generation.generationID)"]
            let model = Self.describeModel(generation)
            switch origin {
            case .new:
                protocolLog.record(.game, "game started", gameID: gameID, fields: modelFields)
                SessionLogger.shared.log("[LICHESS-BOT] game \(gameID) started with \(model)")
            case .resumed(let journal):
                let since = journal.firstJournaledAt.formatted(date: .abbreviated, time: .standard)
                protocolLog.record(.game, "game resumed", gameID: gameID, fields: modelFields.merging(["journal_since": since, "journal_entries": "\(journal.items.count)"]) { current, _ in current })
                SessionLogger.shared.log("[LICHESS-BOT] game \(gameID) resumed (journal since \(since), \(journal.items.count) entries) with \(model)")
            case .resumedWithUnreadableJournal(let journalStartedAt, let reason):
                let since = journalStartedAt.formatted(date: .abbreviated, time: .standard)
                protocolLog.record(.game, "game resumed", gameID: gameID, fields: modelFields.merging(["journal_since": since, "history": "unavailable: \(reason)"]) { current, _ in current })
                SessionLogger.shared.log("[LICHESS-BOT] game \(gameID) resumed (journal since \(since)) with \(model)")
                raiseAlarm("Game \(gameID) was resumed without its history: \(reason). Takebacks, command replies, greeting and goodbye are off for it, since there is no telling what was already done.")
            }
        case .gameSessionEnded(let gameID, let finished):
            if let undetermined = gameOriginResolver.sessionEnded(gameID: gameID, ledger: challengeLedger) {
                writeGameOrigin(undetermined, gameID: gameID)
            }
            gameStartAlertTracker.sessionEnded(gameID: gameID)
            activeGameIDs.remove(gameID)
            if let game = games.first(where: { $0.id == gameID }) {
                game.markSessionEnded("the game session ended")
            }
            protocolLog.record(.game, "game session ended", gameID: gameID)
            if !finished, let reconciler = runtime?.reconciler {
                // The session was the game's filing owner, so the
                // reconciler left it alone, and with no finish in its
                // journal nothing else hands it over: without this it
                // would wait in InProgress/ for the next go-online's launch
                // recovery. The export settles how it ended (or, for a game
                // Lichess deleted, ends in the reconciler's alarm). A game
                // that comes back — a replayed `gameStart` starts a new
                // session — is left to that session by the owner check.
                protocolLog.record(.game, "session ended without a finish; handed to filing", gameID: gameID)
                Task {
                    await reconciler.enqueue(gameID: gameID)
                }
            }
            updateAutoFollow()
            finishIfDrained()
            scheduleChallengeQueuePump()
        case .anomaly(let text):
            protocolLog.record(.anomaly, text)
        case .eventStreamLine(let data, let receivedAt):
            protocolLog.record(.stream, String(decoding: data, as: UTF8.self), fields: ["stream": "event"], at: receivedAt)
        case .eventStreamGaps(let summary):
            protocolLog.record(.stream, "event-stream keep-alive gaps", fields: [
                "window_s": String(format: "%.1f", summary.windowSeconds),
                "count": "\(summary.gapCount)",
                "mean_s": String(format: "%.2f", summary.meanSeconds),
                "max_s": String(format: "%.2f", summary.maximumSeconds),
            ])
        case .eventStreamLongGap(let seconds):
            protocolLog.record(.stream, String(format: "event-stream silence of %.1f s", seconds))
        case .outgoingChallengeResolved(let challengeID, let outcome):
            let text: String
            switch outcome {
            case .accepted(let gameID):
                text = "accepted; game \(gameID)"
                resolveChallengeOutcome(challengeID: challengeID, .accepted)
                // The game holds its slot from here, though its session is
                // still being set up; without this, the slot would look free
                // until the next poll mirrors the manager's starting games.
                if !activeGameIDs.contains(gameID) {
                    acceptedAwaitingStartIDs.insert(gameID)
                }
            case .declined(let reason, let reasonKey):
                text = "declined" + (reason.map { ": \($0)" } ?? "")
                resolveChallengeOutcome(challengeID: challengeID, .declined(LichessBotDeclineReasonRecord(reasonKey: reasonKey)))
                if let pending = pendingChallenges.first(where: { $0.id == challengeID }),
                   let resend = matchmakingCasualResend(for: pending, reasonKey: reasonKey) {
                    // No cool-down and no manual offer yet: the resend's
                    // outcome decides both.
                    startMatchmakingCasualResend(resend)
                } else {
                    if let pending = pendingChallenges.first(where: { $0.id == challengeID }) {
                        recordDeclineCooldown(pending.username)
                    }
                    if LichessBotDeclineReasonRecord(reasonKey: reasonKey) == .known(.casual),
                       let pending = pendingChallenges.first(where: { $0.id == challengeID }),
                       pending.request.rated {
                        var casual = pending.request
                        casual.rated = false
                        casualResendOffer = CasualResendOffer(username: pending.username, request: casual)
                    }
                }
            case .canceled:
                text = "canceled"
                resolveChallengeOutcome(challengeID: challengeID, .canceled)
            }
            if let pending = pendingChallenges.first(where: { $0.id == challengeID }) {
                lastChallengeOutcome = "\(pending.username): \(text)"
            } else {
                lastChallengeOutcome = "challenge \(challengeID): \(text)"
            }
            pendingChallenges.removeAll { $0.id == challengeID }
            protocolLog.record(.challenge, "outgoing challenge \(text)", fields: ["challenge": challengeID])
            scheduleChallengeQueuePump()
        case .oneGameStarted(let gameID):
            drainRequested = true
            connection = .draining
            protocolLog.record(.lifecycle, "one game started (\(gameID)); draining")
        case .stopped(let reason):
            // The manager stopped on its own: the gate closed, the token was
            // rejected, or a takeover.
            failRuntime(reason)
        }
    }

    /// Gate events are already in the protocol log (the gate's own hook
    /// writes them); this reacts to the ones that change the bot's state.
    private func handle(_ event: LichessBotGateEvent) {
        switch event {
        case .rateLimited(let cooldown, let label, _, _):
            // No new games until a while after the cooldown ends (plan §5.4);
            // games in progress go on once it ends.
            let cooldownSeconds = TimeInterval(cooldown.components.seconds)
            let end = LichessBotNewGameHoldEnd.at(Date().addingTimeInterval(cooldownSeconds + TimeInterval(settings.connection.postRateLimitDrainMinutes * 60)))
            raiseAlarm("Rate limited by Lichess on \(label); every request waits \(cooldown), and no new games \(Self.describe(end))")
            Task {
                await holdNewGames(.rateLimit, until: end)
            }
        case .ownBotGameLimitRefused(let refusal, let label, _):
            recordOwnBotGameLimit(refusal, label: label)
        case .breakerTripped(let count, let window):
            let breaker = settings.breakers.rateLimit
            Task {
                await tripBreaker(.rateLimitBreaker, resumesAutomatically: breaker.resumesAutomatically, resumeAfterMinutes: breaker.resumeAfterMinutes,
                                  detail: "\(count) HTTP 429 responses within \(window)")
            }
        case .closed(let reason):
            // Only a failed cooldown timer closes the gate: nothing can be
            // sent safely, so no game can go on either.
            failRuntime("request gate closed: \(reason)")
        default:
            break
        }
    }

    /// Stop new games for `reason` until `end` (`LichessBotNewGameHolds`);
    /// games in progress go on. A hold only the operator can end drains, so
    /// the bot goes offline once they finish.
    private func holdNewGames(_ reason: LichessBotNewGameHoldReason, until end: LichessBotNewGameHoldEnd) async {
        newGameHolds.hold(reason, until: end)
        protocolLog.record(.lifecycle, "new-games hold: \(reason.label) \(Self.describe(end))")
        guard let manager = runtime?.manager else { return }
        await pushNewGameHold(to: manager)
        guard runtime?.manager === manager, newGameHolds.isHolding else { return }
        if newGameHolds.requiresOperator {
            if !drainRequested {
                await drain()
            }
        } else if connection == .online {
            connection = .draining
        }
    }

    /// A circuit breaker tripped: alarm, and hold new games per its resume
    /// setting.
    private func tripBreaker(_ reason: LichessBotNewGameHoldReason, resumesAutomatically: Bool, resumeAfterMinutes: Int, detail: String) async {
        let end: LichessBotNewGameHoldEnd = resumesAutomatically
            ? .at(Date().addingTimeInterval(TimeInterval(resumeAfterMinutes * 60)))
            : .whenOperatorGoesOnline
        raiseAlarm("Circuit breaker, \(reason.label): \(detail); no new games \(Self.describe(end)); games in progress continue")
        await holdNewGames(reason, until: end)
    }

    /// Dated holds that are over end. With none left the manager accepts
    /// again, and the state follows it, unless something else (a drain,
    /// "one game") stopped it.
    private func releaseExpiredHolds() async {
        let ended = newGameHolds.expire(now: Date())
        guard !ended.isEmpty else { return }
        for reason in ended {
            protocolLog.record(.lifecycle, "new-games hold over: \(reason.label)")
            SessionLogger.shared.log("[LICHESS-BOT] new-games hold over: \(reason.label)")
        }
        guard !newGameHolds.isHolding, let manager = runtime?.manager else { return }
        await pushNewGameHold(to: manager)
        let accepting = await manager.isAcceptingNewGames
        // A new hold may have started during either wait.
        guard runtime?.manager === manager, !newGameHolds.isHolding, connection == .draining, accepting, !drainRequested else { return }
        connection = .online
        protocolLog.record(.lifecycle, "no holds left; accepting games again")
    }

    /// Make the manager's flag agree with `newGameHolds`. Re-read after each
    /// push: a hold that starts or ends during the wait is pushed too, so
    /// whichever caller finishes last leaves the two in agreement.
    private func pushNewGameHold(to manager: LichessBotSessionManager) async {
        var pushed: Bool?
        while pushed != newGameHolds.isHolding {
            let holding = newGameHolds.isHolding
            await manager.setNewGameHold(holding)
            guard runtime?.manager === manager else { return }
            pushed = holding
        }
    }

    /// The holds in force, for the Overview and the outgoing-send reason.
    var newGameHoldSummary: String? {
        newGameHolds.summary { $0.formatted(date: .omitted, time: .shortened) }
    }

    nonisolated static func describe(_ end: LichessBotNewGameHoldEnd) -> String {
        switch end {
        case .at(let date):
            return "until \(date.formatted(date: .omitted, time: .shortened))"
        case .whenOperatorGoesOnline:
            return "until you go online (the bot goes offline once its games finish)"
        }
    }

    nonisolated static func rateLimitPolicy(_ settings: LichessBotSettings) -> LichessBotRateLimit.Policy {
        LichessBotRateLimit.Policy(
            breakerCount: settings.breakers.rateLimit.count,
            breakerWindow: .seconds(settings.breakers.rateLimit.windowMinutes * 60),
            cooldownMargin: .seconds(settings.connection.rateLimitCooldownMarginSeconds))
    }

    nonisolated static func makeLostOnTimeBreaker(_ breakers: LichessBotBreakerSettings) -> LichessBotLostOnTimeBreaker {
        LichessBotLostOnTimeBreaker(count: breakers.lostOnTime.count, windowGames: breakers.lostOnTime.windowGames)
    }

    nonisolated static func makeEventRateBreaker(_ breaker: LichessBotTimedBreakerSettings) -> LichessBotEventRateBreaker {
        LichessBotEventRateBreaker(count: breaker.count, windowMinutes: breaker.windowMinutes)
    }

    /// Refresh the Overview's account (ratings, game counts) once a game is
    /// filed. Housekeeping priority, so the gate never starts it while any
    /// game awaits our move; a failure is logged and the previous values
    /// stay on screen.
    private func refreshAccountAfterGame() async {
        do {
            let client = try await accountClient()
            account = try await client.account()
        } catch {
            protocolLog.record(.account, "account refresh after a game failed: \(Self.safeDescription(error))")
        }
    }

    private func handle(_ event: LichessBotReconcilerEvent) {
        switch event {
        case .finalized(let finalized):
            runtime?.journal.markFinalized(gameID: finalized.record.gameID)
            unreconciledGameIDs.removeAll { $0 == finalized.record.gameID }
            if let failure = finalized.indexUpdateFailure {
                raiseAlarm("Game \(finalized.record.gameID) is filed, but updating the games index failed: \(failure). The index is rebuilt on its next load.")
            }
            SessionLogger.shared.log(LichessBotRecordStore.summaryLine(finalized.record))
            protocolLog.record(.game, "finalized (\(finalized.record.reconciliation.outcome.rawValue))", gameID: finalized.record.gameID, fields: ["mismatches": finalized.record.reconciliation.mismatches.joined(separator: "; ")])
            // The index filing wrote, when it wrote one; otherwise load it
            // (a failed update is rebuilt by the load).
            let updatedIndex = finalized.updatedIndex
            if let updatedIndex {
                assignIndex(updatedIndex)
            }
            Task {
                if updatedIndex == nil {
                    await refreshIndex()
                }
                await refreshAccountAfterGame()
            }
        case .waiting(let gameID, let reason, let retryIn):
            protocolLog.record(.game, "reconciliation waiting: \(reason); retry in \(retryIn)", gameID: gameID)
        case .unreconciled(let gameID, let reason):
            if !unreconciledGameIDs.contains(gameID) {
                unreconciledGameIDs.append(gameID)
            }
            raiseAlarm("Game \(gameID) is unreconciled: \(reason)")
        case .finalizeFailed(let gameID, let error):
            raiseAlarm("Filing game \(gameID) failed: \(error)")
        case .quarantined(let gameID, let reason):
            if !unreconciledGameIDs.contains(gameID) {
                unreconciledGameIDs.append(gameID)
            }
            raiseAlarm("Game \(gameID) can't be filed and won't be retried until the bot next goes online: \(reason).")
        case .alreadyFiled(let gameID):
            runtime?.journal.markFinalized(gameID: gameID)
            unreconciledGameIDs.removeAll { $0 == gameID }
            protocolLog.record(.game, "already filed; nothing to do", gameID: gameID)
        case .nothingToFile(let gameID, let reason):
            unreconciledGameIDs.removeAll { $0 == gameID }
            raiseAlarm("Game \(gameID) was handed to filing, but \(reason); nothing was filed.")
        case .stopped(let reason):
            protocolLog.record(.lifecycle, "reconciler stopped: \(reason)")
        }
    }

    /// Once draining leaves no games: when quitting, stop at once (launch
    /// recovery files anything unfinished); otherwise first give the
    /// reconciler a bounded time to file the finished games' records, then
    /// go offline.
    private func finishIfDrained() {
        guard connection == .draining, drainRequested, !hasGamesInPlay else { return }
        if finishing == .quit {
            stopRuntime(reason: "drained for quit")
            completeQuitIfPending(quit: true)
            return
        }
        guard !isFilingRecords else { return }
        isFilingRecords = true
        Task {
            await fileRecordsThenStop()
        }
    }

    private func fileRecordsThenStop() async {
        let generationAtStart = runtimeGeneration
        // Every await can outlive this runtime; nothing is written after it.
        func current() -> Bool { runtimeGeneration == generationAtStart }
        defer {
            // Teardown clears the flag itself; a stale filing must not clear
            // the flag a newer runtime's drain set.
            if current() { isFilingRecords = false }
        }
        let started = Date()
        while current(), let reconciler = runtime?.reconciler, Date().timeIntervalSince(started) < Self.filingTimeLimitSeconds {
            // The finished game's enqueue happens on its own task: allow a
            // moment for it to land before trusting an empty queue.
            let due = await reconciler.dueGameIDs
            guard current() else { return }
            if due.isEmpty && Date().timeIntervalSince(started) >= Self.filingSettleSeconds {
                break
            }
            do {
                try await Task.sleep(for: .seconds(1))
            } catch {
                return
            }
        }
        guard current(), runtime != nil, connection == .draining, !hasGamesInPlay else { return }
        if let reconciler = runtime?.reconciler {
            let unfiled = await reconciler.queuedGameIDs
            guard current() else { return }
            if !unfiled.isEmpty {
                protocolLog.record(.game, "going offline with \(unfiled.count) game(s) not yet filed; launch recovery will file them", fields: ["games": unfiled.joined(separator: ",")])
            }
        }
        stopRuntime(reason: oneGameRequested ? "one game finished" : "drained")
        // A breaker that waits for the operator drained the bot: it stays
        // stopped, saying why, until the operator goes online.
        if newGameHolds.requiresOperator, let holds = newGameHoldSummary {
            connection = .error("Stopped for new games: \(holds)")
        }
        // A quit asked for while records were being filed is answered now.
        completeQuitIfPending(quit: true)
    }

    /// Longest a drain waits for records to be filed before going offline.
    private static let filingTimeLimitSeconds: TimeInterval = 120
    /// How long an empty filing queue must wait before it is trusted, since
    /// a finished game's enqueue lands on its own task.
    private static let filingSettleSeconds: TimeInterval = 3

    /// A game's operator move pacing (plan §14.3c). A game not in the list
    /// has no controls on screen, so no pacing.
    private func pacingSnapshot(for gameID: String) -> LichessBotMovePacingSnapshot {
        games.first { $0.id == gameID }?.pacingSnapshot ?? LichessBotMovePacingSnapshot()
    }

    /// Send the operator's own chat message in a live game (plan §14.3c).
    /// It is labeled "operator chat" in the transcript and journal, apart
    /// from DCM's automatic messages.
    func sendOperatorChat(gameID: String, room: LichessBotChatRoom, text: String) async throws {
        guard let runtime else {
            throw LichessBotControllerError.notOnline
        }
        let message = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if let problem = LichessBotOperatorChat.problem(with: message) {
            throw LichessBotControllerError.chatNotSendable(problem)
        }
        try await runtime.client.chat(gameID: gameID, room: room, text: message, label: "operator chat")
        let sent = LichessBotGameEvent.chatSent(room: room, text: message, origin: .operator)
        listedGame(gameID)?.apply(sent)
        await runtime.journal.gameEvent(gameID: gameID, sent)
    }

    /// The listed game with this id, if any.
    private func listedGame(_ gameID: String) -> LichessBotLiveGame? {
        games.first { $0.id == gameID }
    }

    /// List a game whose session just started: a new game, or one listed
    /// from before going offline, which is followed again. The same object
    /// is kept wherever it still exists — listed, or dismissed or pruned
    /// but still held by a pop-out window — so that window keeps updating.
    /// A resumed game keeps the time its journal was started; the list
    /// stays in start order (oldest first), since resumed games can come
    /// back in any order.
    private func listStartedGame(_ gameID: String, origin: LichessBotSessionOrigin) {
        if let existing = listedGame(gameID) {
            existing.resumeFollowing()
            return
        }
        let game: LichessBotLiveGame
        if let retained = retainedLiveGames[gameID]?.game {
            // It already holds the game's history from this launch.
            game = retained
            game.resumeFollowing()
        } else {
            switch origin {
            case .new:
                game = LichessBotLiveGame(id: gameID, startedAt: Date(), ourAccountID: accountID)
            case .resumed(let journal):
                game = LichessBotLiveGame(id: gameID, startedAt: journal.firstJournaledAt, ourAccountID: accountID)
                // Before it is listed, so no view redraws entry by entry.
                game.replay(journal)
            case .resumedWithUnreadableJournal(let journalStartedAt, let reason):
                game = LichessBotLiveGame(id: gameID, startedAt: journalStartedAt, ourAccountID: accountID)
                game.apply(.anomaly("resumed without its earlier history: \(reason)"))
            }
            retainedLiveGames = retainedLiveGames.filter { $0.value.game != nil }
            retainedLiveGames[gameID] = WeakLiveGame(game: game)
        }
        let position = games.firstIndex { $0.startedAt > game.startedAt } ?? games.endIndex
        games.insert(game, at: position)
    }

    /// A live game, held weakly: a game window (or the list) keeps it alive.
    private struct WeakLiveGame {
        weak var game: LichessBotLiveGame?
    }

    /// Every live game this launch created, held weakly, by id: a game
    /// dismissed or pruned while a pop-out window still shows it is listed
    /// again as that same object when its session resumes.
    @ObservationIgnored private var retainedLiveGames: [String: WeakLiveGame] = [:]

    private func raiseAlarm(_ rawText: String) {
        let text = LichessBotRedaction.redact(rawText)
        let now = Date()
        if let index = alarms.lastIndex(where: { $0.text == text }) {
            var repeated = alarms.remove(at: index)
            repeated.lastAt = now
            repeated.repeatCount += 1
            // Last-raised order, so the card's newest-first list shows it on top.
            alarms.append(repeated)
        } else {
            alarms.append(Alarm(id: nextAlarmID, firstAt: now, lastAt: now, text: text, repeatCount: 1))
            nextAlarmID += 1
            if alarms.count > Self.alarmLimit {
                droppedAlarmCount += alarms.count - Self.alarmLimit
                alarms.removeFirst(alarms.count - Self.alarmLimit)
            }
        }
        // Every raise is logged, repeats included.
        protocolLog.record(.anomaly, text)
        SessionLogger.shared.log("[ALARM] LICHESS-BOT \(text)")
    }

    // MARK: - Descriptions for the protocol log

    nonisolated static func describe(_ record: LichessBotRequestRecord) -> String {
        var text = "\(record.method) \(record.path) (\(record.label))"
        if let status = record.status {
            text += " \(status)"
        }
        if let roundTrip = record.roundTripMilliseconds {
            text += String(format: " %.0f ms", roundTrip)
        }
        text += String(format: " queued %.0f ms", record.queuedMilliseconds)
        if let networkProtocol = record.networkProtocol {
            text += " \(networkProtocol)"
        }
        if !record.formFields.isEmpty {
            text += " " + record.formFields.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: "&")
        }
        if let message = record.errorMessage {
            text += " error: \(message)"
        }
        if let failure = record.failure {
            text += " failed: \(failure)"
        }
        return text
    }

    nonisolated static func describe(_ event: LichessBotGateEvent) -> String {
        switch event {
        case .requestStarted(let id, let priority, let label):
            return "gate: start #\(id) \(priority.label) \(label)"
        case .requestFinished(let id, let priority, let label, let status, let latency, let retryAfter):
            return "gate: done #\(id) \(priority.label) \(label) \(status) \(latency)" + (retryAfter.map { " Retry-After=\($0)" } ?? "")
        case .requestFailed(let id, let priority, let label, let error, let latency):
            return "gate: failed #\(id) \(priority.label) \(label) after \(latency): \(error)"
        case .rateLimited(let cooldown, let label, let priority, let counts):
            let breakdown = counts.sorted { $0.key.label < $1.key.label }.map { "\($0.key.label)=\($0.value)" }.joined(separator: ",")
            return "gate: 429 on \(priority.label) \(label); cooldown \(cooldown); last minute \(breakdown)"
        case .ownBotGameLimitRefused(let refusal, let label, let priority):
            return "gate: 429 on \(priority.label) \(label) is DCM's daily bot-game limit, not a request rate: no cooldown, not counted toward the breaker (ratelimit.seconds \(refusal.secondsUntilClear.map(String.init) ?? "absent"))"
        case .cooldownEnded:
            return "gate: cooldown ended"
        case .breakerTripped(let count, let window):
            return "gate: breaker tripped (\(count) 429s within \(window))"
        case .closed(let reason):
            return "gate: closed (\(reason))"
        case .reopened:
            return "gate: reopened"
        }
    }

    nonisolated static func kind(of event: LichessBotGateEvent) -> LichessBotProtocolEventKind {
        switch event {
        case .rateLimited, .cooldownEnded: return .rateLimit
        case .ownBotGameLimitRefused: return .challenge
        case .breakerTripped: return .breaker
        case .closed, .reopened: return .lifecycle
        case .requestStarted, .requestFinished, .requestFailed: return .request
        }
    }

    /// The protocol-log line for a challenge response that got no answer
    /// and will be sent again.
    nonisolated static func describeRetry(of response: LichessBotChallengeResponseKind, attempt: Int, delay: Duration, error: String) -> String {
        "challenge \(response.rawValue) got no answer (attempt \(attempt)): \(LichessBotRedaction.redact(error)); retrying in \(delay)"
    }

    nonisolated static func describe(_ decision: LichessBotChallengeDecision) -> String {
        switch decision {
        case .accept:
            return "accept"
        case .decline(let reason, let rule):
            return "decline (\(reason.rawValue)): \(rule)"
        case .ignore(let rule):
            return "ignore: \(rule)"
        }
    }
}

enum LichessBotControllerError: LocalizedError, Equatable {
    case noToken
    case tokenInvalid
    case tokenForWrongAccount(String)
    case notABot
    case notOnline
    case concurrentGameLimit(limit: Int, committed: Int)
    case perOpponentGameLimit(username: String, limit: Int, committed: Int)
    case noSuchPlayer(String)
    case opponentOffline(String)
    case missingChallengeScope
    case chatNotSendable(String)
    /// The operator pressed Go Offline while going online; `step` is the
    /// step that had just finished.
    case goingOnlineCancelled(step: LichessBotGoingOnlineStep)
    /// The bot shut down (the app is quitting) while going online.
    case shutDownWhileGoingOnline
    /// Lichess refused DCM for being at its daily bot-game limit and the
    /// time it gave hasn't passed (`LichessBotBotGameBudget.Block`).
    case botGameBudget(LichessBotBotGameBudget.Block)

    var errorDescription: String? {
        switch self {
        case .noToken:
            return "No Lichess token is saved. Add one in Settings ▸ Account."
        case .tokenInvalid:
            return "Lichess reports the saved token as invalid or revoked. Replace it in Settings ▸ Account."
        case .tokenForWrongAccount(let userID):
            return "The saved token belongs to \(userID), not the configured account"
        case .notABot:
            return "The account is not a BOT account yet. Upgrade it in Settings ▸ Account."
        case .notOnline:
            return "The bot must be online to do that"
        case .concurrentGameLimit(let limit, let committed):
            return "Games in progress, accepted, and challenges waiting already total \(committed); the concurrent-game limit is \(limit)"
        case .perOpponentGameLimit(let username, let limit, let committed):
            return "Games in progress, accepted, and challenges waiting with \(username) already total \(committed); the per-opponent limit is \(limit)"
        case .missingChallengeScope:
            return "The token lacks the challenge:write scope needed to send challenges"
        case .noSuchPlayer(let username):
            return "No Lichess player is named “\(username)”"
        case .opponentOffline(let username):
            return "\(username) is offline. Lichess would keep the challenge open for hours, so it isn't sent."
        case .chatNotSendable(let problem):
            return "Chat not sent: \(problem)"
        case .goingOnlineCancelled(let step):
            return "Going online was cancelled by the operator (\(step.logText))"
        case .shutDownWhileGoingOnline:
            return "The bot has shut down"
        case .botGameBudget(let block):
            return block.reason
        }
    }
}
