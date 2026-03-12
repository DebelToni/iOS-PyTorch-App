//
//  Item.swift
//  CreateML-Test
//
//  Created by Anton Hristov on 12.03.26.
//

import Foundation
import SwiftData

@Model
final class Item {
    var timestamp: Date
    
    init(timestamp: Date) {
        self.timestamp = timestamp
    }
}
